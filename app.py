import streamlit as st
import pandas as pd
import os
import sqlite3
import csv
import io
import re
import hashlib
import copy
from pathlib import Path

from query_pipeline import analyze_question
from ingestion.file_loader import load_uploaded_files
from ingestion.catalog_generator import generate_dataset_catalog
from ingestion.database_writer import write_dataset_database
from ingestion.catalog_adapter import build_query_catalog
from ingestion.dataset_registry import (
    register_dataset,
    list_datasets,
    delete_dataset,
    update_dataset_catalog,
)

from ingestion.semantic_clarification import (
    apply_semantic_clarification,
)

from ingestion.calculated_metrics import (
    add_calculated_metric,
    add_conditional_metric,
    add_ratio_metric,
    approve_calculated_metric,
    reject_calculated_metric,
)

import uuid

CURRENCY_SYMBOL = os.getenv("BUSINESS_CURRENCY_SYMBOL", "₹")
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "business.db")

BUSINESS_CSV_COLUMNS = {
    "customers": {
        "customer_id": ("customer_id", "customer id", "id", "buyer_id", "client_id"),
        "customer_name": ("customer_name", "customer name", "name", "buyer_name", "client_name"),
        "city": ("city", "location", "town"),
        "segment": ("segment", "customer_segment", "customer type", "type"),
    },
    "products": {
        "product_id": ("product_id", "product id", "id", "sku", "product_sku"),
        "product_name": ("product_name", "product name", "name", "item_name", "item"),
        "category": ("category", "product_category", "product category", "type"),
        "price": ("price", "unit_price", "unit price", "price_per_unit"),
    },
    "orders": {
        "order_id": ("order_id", "order id", "id", "transaction_id", "order_number"),
        "customer_id": ("customer_id", "customer id", "buyer_id", "client_id"),
        "product_id": ("product_id", "product id", "sku", "product_sku"),
        "order_date": ("order_date", "order date", "date", "purchase_date", "transaction_date"),
        "quantity": ("quantity", "qty", "units", "unit_count"),
        "status": ("status", "order_status"),
        "revenue": ("revenue", "sales", "sales_amount", "order_total", "total_amount", "amount"),
    },
}


def normalize_csv_columns(uploaded_file, table_name):
    """Map a CSV's familiar column names to this app's analytics schema."""
    uploaded_file.seek(0)
    frame = pd.read_csv(uploaded_file, dtype="string")
    if frame.empty:
        raise ValueError("The CSV has no data rows.")

    normalized_headers = {
        column: re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_")
        for column in frame.columns
    }
    if len(set(normalized_headers.values())) != len(normalized_headers):
        raise ValueError("Two or more CSV columns have the same normalized name.")

    mapping = {}
    for canonical_name, aliases in BUSINESS_CSV_COLUMNS[table_name].items():
        candidates = {
            re.sub(r"[^a-z0-9]+", "_", alias.strip().lower()).strip("_")
            for alias in aliases
        }
        matches = [original for original, normalized in normalized_headers.items() if normalized in candidates]
        if len(matches) != 1:
            if not matches:
                raise ValueError(f"Could not detect a column for '{canonical_name}'.")
            raise ValueError(f"More than one CSV column could map to '{canonical_name}'. Rename one and try again.")
        mapping[matches[0]] = canonical_name

    result = frame.rename(columns=mapping)[list(BUSINESS_CSV_COLUMNS[table_name])].copy()
    for column in result.columns:
        result[column] = result[column].replace(r"^\s*$", pd.NA, regex=True)
    if result.isna().any().any():
        raise ValueError("A required column contains blank or missing values.")

    for column in ("customer_id", "product_id", "order_id"):
        if column in result:
            result[column] = result[column].astype(str).str.strip()
    primary_key = {"customers": "customer_id", "products": "product_id", "orders": "order_id"}[table_name]
    if result[primary_key].duplicated().any():
        raise ValueError(f"'{primary_key}' values must be unique in the {table_name} CSV.")

    for column in ("customer_name", "city", "segment", "product_name", "category"):
        if column in result:
            result[column] = result[column].astype(str).str.strip()

    if table_name == "products":
        result["price"] = pd.to_numeric(result["price"], errors="coerce")
        if result["price"].isna().any() or (result["price"] < 0).any():
            raise ValueError("Product prices must be valid non-negative numbers.")
    elif table_name == "orders":
        result["quantity"] = pd.to_numeric(result["quantity"], errors="coerce")
        result["revenue"] = pd.to_numeric(result["revenue"], errors="coerce")
        if result[["quantity", "revenue"]].isna().any().any():
            raise ValueError("Order quantity and revenue must be valid numbers.")
        if (result["quantity"] <= 0).any() or (result["revenue"] < 0).any():
            raise ValueError("Order quantity must be positive and revenue cannot be negative.")

        dates = pd.to_datetime(result["order_date"], errors="coerce")
        if dates.isna().any():
            raise ValueError("Every order date must be a valid date.")
        result["order_date"] = dates.dt.strftime("%Y-%m-%d")

        status_values = {
            "complete": "Completed", "completed": "Completed", "paid": "Completed", "fulfilled": "Completed",
            "cancelled": "Cancelled", "canceled": "Cancelled",
            "refund": "Refunded", "refunded": "Refunded",
        }
        result["status"] = result["status"].astype(str).str.strip().str.lower().map(status_values)
        if result["status"].isna().any():
            raise ValueError("Order status must be Completed, Cancelled, or Refunded (common equivalents are accepted).")

    return result


def replace_business_tables(tables):
    """Stage all uploads, then atomically swap the app's three business tables."""
    import uuid

    staging_names = {name: f"upload_{uuid.uuid4().hex}_{name}" for name in tables}
    with sqlite3.connect(DB_PATH) as connection:
        try:
            for table_name, frame in tables.items():
                frame.to_sql(staging_names[table_name], connection, if_exists="fail", index=False)

            connection.commit()
            connection.execute("BEGIN IMMEDIATE")
            for table_name, staging_name in staging_names.items():
                connection.execute(f'DROP TABLE IF EXISTS "{table_name}"')
                connection.execute(f'ALTER TABLE "{staging_name}" RENAME TO "{table_name}"')
            connection.commit()
        except Exception:
            connection.rollback()
            for staging_name in staging_names.values():
                connection.execute(f'DROP TABLE IF EXISTS "{staging_name}"')
            raise


def format_result_table(data):
    """Make numeric results easier to scan without changing downloaded values."""
    frame = pd.DataFrame(data).copy()
    for column in frame.columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            continue
        name = str(column).lower()
        if any(term in name for term in ("revenue", "sales", "aov", "average_order_value", "price")):
            frame[column] = frame[column].map(
                lambda value: "" if pd.isna(value) else f"{CURRENCY_SYMBOL}{float(value):,.2f}"
            )
        elif "rate" in name or "percent" in name:
            frame[column] = frame[column].map(
                lambda value: "" if pd.isna(value) else f"{float(value):.2f}%"
            )
        elif not name.endswith("_id") and name not in ("id", "year"):
            frame[column] = frame[column].map(
                lambda value: "" if pd.isna(value) else (
                    f"{float(value):,.0f}" if float(value).is_integer()
                    else f"{float(value):,.2f}"
                )
            )
    return frame

st.set_page_config(
    page_title="Business Intelligence RAG Assistant",
    page_icon="📊",
    layout="wide"
)

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    h1 {
        font-size: 2.4rem;
        font-weight: 700;
    }

    [data-testid="stTextInput"] input {
        border-radius: 8px;
        padding: 0.65rem;
    }

    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        padding: 0.45rem 1.2rem;
    }

    [data-testid="stMetric"] {
        padding: 1rem;
        border-radius: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)
# ---------------- LANDING PAGE KPIs ----------------

def get_landing_kpis():
    database_uri = f"{Path(DB_PATH).resolve().as_uri()}?mode=ro"

    con = sqlite3.connect(
        database_uri,
        uri=True
    )
    try:
        rows = con.execute("""
            SELECT
                CAST(SUBSTR(order_date, 1, 4) AS INTEGER) AS year,
                SUM(CASE WHEN status = 'Completed' THEN revenue ELSE 0 END),
                COUNT(order_id),
                ROUND(
                    1.0 * SUM(CASE WHEN status = 'Completed' THEN revenue ELSE 0 END)
                    / NULLIF(COUNT(CASE WHEN status = 'Completed' THEN 1 END), 0),
                    2
                ),
                ROUND(100.0 * COUNT(CASE WHEN status = 'Cancelled' THEN 1 END)
                    / NULLIF(COUNT(order_id), 0), 2),
                ROUND(100.0 * COUNT(CASE WHEN status = 'Refunded' THEN 1 END)
                    / NULLIF(COUNT(order_id), 0), 2)
            FROM orders
            WHERE order_date IS NOT NULL
            GROUP BY SUBSTR(order_date, 1, 4)
            ORDER BY year DESC
            LIMIT 2
        """).fetchall()
    finally:
        con.close()
    return {row[0]: row for row in rows}
def get_custom_dataset_overview(catalog):
    """Return table row counts and available date ranges for an uploaded dataset."""
    database_file = catalog.get("database", {}).get("file")
    tables = catalog.get("tables", {})

    if not database_file or not Path(database_file).is_file():
        raise FileNotFoundError("The active dataset database was not found.")

    database_uri = f"{Path(database_file).resolve().as_uri()}?mode=ro"

    con = sqlite3.connect(database_uri, uri=True)
    overview = []

    try:
        for table_name, table_definition in tables.items():
            quoted_table = '"' + table_name.replace('"', '""') + '"'

            row_count = con.execute(
                f"SELECT COUNT(*) FROM {quoted_table}"
            ).fetchone()[0]

            overview.append({
                "Table": table_name,
                "Rows": row_count,
                "Date range": "Not available",
            })

            date_columns = [
                column_name
                for column_name, data_type
                in table_definition.get("columns", {}).items()
                if data_type == "date"
            ]

            if date_columns:
                ranges = []

                for column_name in date_columns:
                    quoted_column = '"' + column_name.replace('"', '""') + '"'

                    minimum, maximum = con.execute(
                        f"SELECT MIN({quoted_column}), MAX({quoted_column}) "
                        f"FROM {quoted_table}"
                    ).fetchone()

                    if minimum is not None:
                        ranges.append(f"{column_name}: {minimum} to {maximum}")

                if ranges:
                    overview[-1]["Date range"] = "; ".join(ranges)

    finally:
        con.close()

    return overview
def format_business_insight(insight):
    """Convert highest/lowest summaries into readable business insights."""
    import re
    from datetime import datetime

    pattern = (
        r"Highest (.+?):\s*(.*?)\s*\(([\d,.-]+)\)\.\s*"
        r"Lowest (.+?):\s*(.*?)\s*\(([\d,.-]+)\)\.?"
    )

    match = re.fullmatch(pattern, insight.strip(), flags=re.IGNORECASE)

    if not match:
        return insight

    metric, high_label, high_value, low_metric, low_label, low_value = (
        value.strip() for value in match.groups()
    )

    if metric.lower() != low_metric.lower():
        return insight

    def format_value(value):
        number = float(value.replace(",", ""))

        if "revenue" in metric.lower() or "aov" in metric.lower():
            return f"{CURRENCY_SYMBOL}{number / 1_000_000:.2f}M"

        if "rate" in metric.lower():
            return f"{number:.2f}%"

        return f"{number:,.2f}"

    def format_label(label):
        if re.fullmatch(r"\d{4}-\d{2}", label):
            return datetime.strptime(label, "%Y-%m").strftime("%B %Y")
        return label

    high_label = format_label(high_label)
    low_label = format_label(low_label)
    high_value = format_value(high_value)
    low_value = format_value(low_value)


    if re.fullmatch(r"[A-Za-z]+ \d{4}", high_label) and re.fullmatch(
        r"[A-Za-z]+ \d{4}", low_label
    ):
        metric_name = metric.strip()
        if metric_name.lower() == "completed revenue":
            metric_name = "Revenue"

        return (
            f"{metric_name} peaked in **{high_label} ({high_value})** "
            f"and was lowest in **{low_label} ({low_value})**."
        )


    return (
        f"{high_label} had the highest {metric.lower()} "
        f"({high_value}), while {low_label} had the lowest "
        f"({low_value})."
    )

def create_csv_download(data):
    if not data:
        return None

    output = io.StringIO()

    if isinstance(data[0], dict):
        writer = csv.DictWriter(
            output,
            fieldnames=data[0].keys()
        )
        writer.writeheader()
        writer.writerows(data)

    return output.getvalue()
# ---------------- SIDEBAR ----------------
def reset_semantic_approval(approval_key):
    """Reset approval whenever a semantic value is edited."""
    st.session_state[approval_key] = False
def get_upload_fingerprint(uploaded_files):
    """Create a stable fingerprint for the currently uploaded files."""
    digest = hashlib.sha256()

    for uploaded_file in sorted(
        uploaded_files,
        key=lambda file: file.name.lower()
    ):
        digest.update(uploaded_file.name.encode("utf-8"))
        digest.update(uploaded_file.getvalue())

    return digest.hexdigest()[:16]

def redact_diagnostics(message):
    """Remove configured credentials before showing process diagnostics."""
    safe_message = str(message)
    for name in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        secret = os.getenv(name)
        if secret:
            safe_message = safe_message.replace(secret, "[redacted]")
    # Also hide common token-shaped strings if a library includes an
    # unrecognized credential in an exception or traceback.
    safe_message = re.sub(
        r"(?i)(api[_-]?key|authorization|x-api-key)(\s*[:=]\s*)([^\s,;]+)",
        r"\1\2[redacted]",
        safe_message,
    )
    return safe_message

with st.sidebar:

    st.markdown("## 📊 BI RAG Assistant")

    selected_llm_provider = st.selectbox(
        "AI provider",
        ["ollama", "claude", "gemini"],
        index=["ollama", "claude", "gemini"].index(
            os.getenv("LLM_PROVIDER", "ollama").lower()
            if os.getenv("LLM_PROVIDER", "ollama").lower() in ("ollama", "claude", "gemini")
            else "ollama"
        ),
        format_func=lambda value: {
            "ollama": "Ollama (local)",
            "claude": "Claude (Anthropic)",
            "gemini": "Gemini (Google)",
        }[value],
    )
    st.caption(
        "Claude and Gemini require their API key in the environment. "
        "Ollama runs locally and must be available at its configured URL."
    )
    selected_key_name = {
        "claude": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }.get(selected_llm_provider)
    if selected_key_name and not os.getenv(selected_key_name):
        st.warning(f"{selected_key_name} is not set. Requests using this provider will fail.")

    with st.expander("Upload business data (CSV)"):
        st.caption(
            "Upload customer, product, and order CSVs. Column names and data types "
            "are detected automatically. This replaces the sample data for everyone "
            "using this app instance; customer isolation is not implemented yet."
        )
        uploads = {
            "customers": st.file_uploader("Customers CSV", type=["csv"], key="business_customers_csv"),
            "products": st.file_uploader("Products CSV", type=["csv"], key="business_products_csv"),
            "orders": st.file_uploader("Orders CSV", type=["csv"], key="business_orders_csv"),
        }
        prepared_tables = {}
        upload_valid = all(uploads.values())
        for table_name, uploaded_file in uploads.items():
            if not uploaded_file:
                continue
            try:
                prepared = normalize_csv_columns(uploaded_file, table_name)
                prepared_tables[table_name] = prepared
            except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as error:
                upload_valid = False
                st.error(f"{table_name.title()} CSV: {error}")
                continue

            st.caption(f"{table_name.title()}: {len(prepared):,} rows; detected columns and types")
            st.dataframe(
                pd.DataFrame({"Column": prepared.columns, "Detected type": prepared.dtypes.astype(str).values}),
                hide_index=True,
                use_container_width=True,
            )

        if all(table_name in prepared_tables for table_name in ("customers", "products", "orders")):
            known_customers = set(prepared_tables["customers"]["customer_id"])
            known_products = set(prepared_tables["products"]["product_id"])
            orders_frame = prepared_tables["orders"]
            missing_customers = ~orders_frame["customer_id"].isin(known_customers)
            missing_products = ~orders_frame["product_id"].isin(known_products)
            if missing_customers.any() or missing_products.any():
                upload_valid = False
                st.error("Some orders refer to customer or product IDs missing from the uploaded files.")

        if upload_valid and len(prepared_tables) == 3:
            if st.button("Use these datasets", type="primary", key="replace_business_data"):
                try:
                    replace_business_tables(prepared_tables)
                except Exception:
                    st.error("Could not load the uploaded data. The current business tables were kept.")
                else:
                    st.success("Uploaded data is ready.")
                    st.rerun()

    # ---------------- CUSTOM DATASET LIFECYCLE ----------------

    active_dataset_path = st.session_state.get(
        "active_custom_dataset_path"
    )

    if active_dataset_path:
        active_path = Path(active_dataset_path).resolve()

        st.markdown("### Active Custom Dataset")
        st.success("A custom dataset is currently active.")

        st.caption(f"Database: {active_path.name}")

        if st.button(
            "Deactivate current dataset",
            key="deactivate_custom_dataset"
        ):
            st.session_state.pop(
                "active_custom_catalog",
                None
            )
            st.session_state.pop(
                "active_custom_dataset_path",
                None
            )
            st.session_state.pop(
                "active_custom_dataset_id",
                None
            )

            st.success(
                "Custom dataset deactivated. "
                "Your saved dataset is preserved."
            )
            st.rerun()

    # ---------------- SAVED DATASETS ----------------

    st.markdown("### Saved Datasets")

    try:
        saved_datasets = list_datasets()

        if not saved_datasets:
            st.info("No saved datasets found.")

        else:
            dataset_options = {
                record["dataset_id"]: record
                for record in saved_datasets
                if isinstance(record, dict)
                and record.get("dataset_id")
            }

            if dataset_options:
                selected_saved_dataset_id = st.selectbox(
                    "Select a saved dataset",
                    options=list(dataset_options.keys()),
                    format_func=lambda dataset_id: (
                        f"{dataset_options[dataset_id].get('name', 'Unnamed Dataset')} "
                        f"({', '.join(dataset_options[dataset_id].get('tables', []))})"
                    ),
                    key="saved_dataset_selector"
                )

                if active_dataset_path:
                    st.info(
                        "Deactivate the current dataset before "
                        "reactivating a saved dataset."
                    )

                elif st.button(
                    "Reactivate selected dataset",
                    type="primary",
                    key="reactivate_saved_dataset"
                ):
                    selected_record = dataset_options[
                        selected_saved_dataset_id
                    ]

                    try:
                        managed_directory = (
                            Path(__file__).resolve().parent
                            / "data"
                            / "uploaded_datasets"
                        ).resolve()

                        database_path = Path(
                            selected_record.get("database_path", "")
                        ).resolve()

                        catalog = selected_record.get("catalog")

                        if (
                            database_path.parent != managed_directory
                            or not database_path.name.startswith("dataset_")
                            or database_path.suffix.lower() != ".db"
                        ):
                            raise ValueError(
                                "The saved database path is invalid."
                            )

                        if not database_path.is_file():
                            raise FileNotFoundError(
                                "The saved dataset database no longer exists."
                            )

                        if not isinstance(catalog, dict):
                            raise ValueError(
                                "The saved dataset catalog is missing or invalid."
                            )

                        catalog_database = catalog.get(
                            "database", {}
                        ).get("file")

                        if (
                            not catalog_database
                            or Path(catalog_database).resolve() != database_path
                        ):
                            raise ValueError(
                                "The saved catalog and database paths do not match."
                            )
                        # Repair saved LEFT JOIN orientation for the root table.
                        root_table = catalog.get(
                            "default_settings", {}
                        ).get("root_table")

                        joins_changed = False

                        for join in catalog.get("joins", []):
                            if (
                                join.get("type", "inner").lower() == "left"
                                and join.get("right_table") == root_table
                            ):
                                join["left_table"], join["right_table"] = (
                                    join["right_table"],
                                    join["left_table"],
                                )
                                join["left_column"], join["right_column"] = (
                                    join["right_column"],
                                    join["left_column"],
                                )
                                joins_changed = True

                        if joins_changed:
                            update_dataset_catalog(
                                selected_saved_dataset_id,
                                catalog,
                            )
                        st.session_state["active_custom_catalog"] = catalog
                        st.session_state["active_custom_dataset_path"] = str(
                            database_path
                        )
                        st.session_state["active_custom_dataset_id"] = (
                            selected_saved_dataset_id
                        )

                        st.success(
                            f"'{selected_record['name']}' activated successfully."
                        )
                        st.rerun()

                    except Exception as error:
                        st.error(
                            f"Could not reactivate this dataset: {error}"
                        )

            if dataset_options:
                selected_record = dataset_options[
                    selected_saved_dataset_id
                ]

                active_dataset_id = st.session_state.get(
                    "active_custom_dataset_id"
                )
                active_path = st.session_state.get(
                    "active_custom_dataset_path"
                )

                selected_path = Path(
                    selected_record.get("database_path", "")
                ).resolve()

                is_active_dataset = (
                    selected_saved_dataset_id == active_dataset_id
                    or (
                        active_path
                        and selected_path == Path(active_path).resolve()
                    )
                )

                st.markdown("#### Dataset management")

                if is_active_dataset:
                    st.warning(
                        "Deactivate this dataset before deleting it."
                    )
                else:
                    confirmation_key = (
                        f"confirm_dataset_deletion_{selected_saved_dataset_id}"
                    )

                    confirm_delete = st.checkbox(
                        f"I confirm that I want to permanently delete "
                        f"'{selected_record.get('name', 'this dataset')}' "
                        "and its database.",
                        key=confirmation_key
                    )

                    if st.button(
                        "Delete selected dataset",
                        type="secondary",
                        disabled=not confirm_delete,
                        key="delete_saved_dataset"
                    ):
                        try:
                            deleted_record = delete_dataset(
                                selected_saved_dataset_id
                            )

                            st.session_state.pop(
                                "saved_dataset_selector",
                                None
                            )
                            st.session_state.pop(
                                f"confirm_dataset_deletion_{selected_saved_dataset_id}",
                                None
                            )

                            st.success(
                                f"'{deleted_record['name']}' "
                                "and its database were deleted."
                            )
                            st.rerun()

                        except Exception as error:
                            st.error(
                                f"Could not delete the dataset: {error}"
                            )

    except Exception as error:
        st.error(f"Could not load saved datasets: {error}")

    # ---------------- CUSTOM DATASET UPLOAD ----------------

    with st.expander("Upload a custom dataset (CSV / Excel)"):

        st.caption(
            "Upload one or more CSV or Excel files. "
            "The assistant will inspect their structure, detect "
            "possible relationships, and generate a dataset catalog. "
            "This preview does not modify the existing business database."
        )

        dataset_name = st.text_input(
            "Dataset name",
            value="Uploaded Dataset",
            placeholder="e.g. Branch and Loan Analysis",
            key="custom_dataset_name"
        )

        custom_uploads = st.file_uploader(
            "Choose dataset files",
            type=["csv", "xlsx"],
            accept_multiple_files=True,
            key="custom_dataset_uploads"
        )

        if custom_uploads:
            try:
                custom_datasets = load_uploaded_files(custom_uploads)

                custom_catalog = generate_dataset_catalog(
                    custom_datasets
                )

                # Preserve semantic review edits across Streamlit reruns.
                upload_fingerprint = get_upload_fingerprint(
                    custom_uploads
                )

                review_catalog_key = (
                    f"semantic_review_catalog_{upload_fingerprint}"
                )

                previous_fingerprint = st.session_state.get(
                    "semantic_review_fingerprint"
                )

                if previous_fingerprint != upload_fingerprint:
                    if previous_fingerprint:
                        st.session_state.pop(
                            f"semantic_review_catalog_{previous_fingerprint}",
                            None
                        )

                    st.session_state["semantic_review_fingerprint"] = (
                        upload_fingerprint
                    )

                    st.session_state[review_catalog_key] = copy.deepcopy(
                        custom_catalog
                    )
                else:
                    custom_catalog = copy.deepcopy(
                        st.session_state.get(
                            review_catalog_key,
                            custom_catalog
                        )
                    )

                st.success(
                    f"Successfully inspected {len(custom_datasets)} table(s)."
                )

                st.markdown("#### Dataset overview")

                overview_cols = st.columns(2)

                with overview_cols[0]:
                    st.metric(
                        "Tables detected",
                        len(custom_datasets)
                    )

                with overview_cols[1]:
                    st.metric(
                        "Relationships detected",
                        len(custom_catalog.get("relationships", []))
                    )

                st.markdown("#### Table details")

                for table_name, dataframe in custom_datasets.items():

                    with st.expander(
                        f"{table_name} ({len(dataframe):,} rows)"
                    ):
                        st.write(
                            f"**Columns:** {len(dataframe.columns)}"
                        )

                        st.dataframe(
                            dataframe.head(5),
                            use_container_width=True,
                            hide_index=True
                        )

                st.markdown("#### Detected relationships")

                relationships = custom_catalog.get(
                    "relationships", []
                )

                if relationships:
                    st.dataframe(
                        pd.DataFrame(relationships),
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info(
                        "No relationships were detected between the uploaded tables."
                    )
                # ---------------- SEMANTIC REVIEW ----------------

                st.markdown("#### Semantic Review")
                st.caption(
                    "Review the suggested meaning of each column. "
                    "Editing a value resets its approval. "
                    "Only explicitly approved definitions are confirmed."
                )

                role_options = [
                    "measure",
                    "dimension",
                    "id",
                    "date",
                ]

                aggregation_options = [
                    "Not set",
                    "sum",
                    "avg",
                    "min",
                    "max",
                ]

                percentage_options = [
                    "Not specified",
                    "0_to_1",
                    "0_to_100",
                    "Not applicable",
                ]

                direction_options = [
                    "Not specified",
                    "higher",
                    "lower",
                    "neutral",
                    "Not applicable",
                ]

                for table_name, table_profile in custom_catalog["tables"].items():

                    st.markdown(f"**Table: {table_name}**")

                    for column_name, column_profile in table_profile["columns"].items():

                        semantic_profile = column_profile.get(
                            "semantic_profile", {}
                        )

                        field_approval = semantic_profile.setdefault(
                            "field_approval",
                            {
                                "role": "pending",
                                "default_aggregation": "pending",
                                "unit": "pending",
                                "percentage_scale": "pending",
                                "better_direction": "pending",
                            },
                        )

                        prefix = (
                            f"semantic_{upload_fingerprint}_"
                            f"{table_name}_{column_name}"
                        )

                        with st.expander(f"Review: {column_name}"):

                            st.caption(
                                f"Detected data type: {column_profile.get('data_type', 'unknown')}"
                            )

                            # Role
                            role_key = f"{prefix}_role"
                            role_approval_key = f"{prefix}_role_approved"

                            role_default = semantic_profile.get("role")

                            if role_default not in role_options:
                                role_default = "dimension"

                            st.selectbox(
                                "Column role",
                                role_options,
                                index=role_options.index(role_default),
                                key=role_key,
                                on_change=reset_semantic_approval,
                                args=(role_approval_key,),
                            )

                            st.session_state.setdefault(
                                role_approval_key,
                                field_approval.get("role") == "approved"
                            )

                            st.checkbox(
                                "Approve role",
                                key=role_approval_key,
                            )

                            # Default aggregation
                            aggregation_key = f"{prefix}_aggregation"
                            aggregation_approval_key = (
                                f"{prefix}_aggregation_approved"
                            )

                            aggregation_default = semantic_profile.get(
                                "default_aggregation"
                            )

                            if aggregation_default not in aggregation_options:
                                aggregation_default = "Not set"

                            st.selectbox(
                                "Default aggregation",
                                aggregation_options,
                                index=aggregation_options.index(
                                    aggregation_default
                                ),
                                key=aggregation_key,
                                on_change=reset_semantic_approval,
                                args=(aggregation_approval_key,),
                            )

                            st.checkbox(
                                "Approve default aggregation",
                                value=(
                                    field_approval.get("default_aggregation")
                                    == "approved"
                                ),
                                key=aggregation_approval_key,
                            )

                            # Unit
                            unit_key = f"{prefix}_unit"
                            unit_approval_key = f"{prefix}_unit_approved"

                            st.text_input(
                                "Unit (e.g. INR, USD, count, hours)",
                                value=semantic_profile.get("unit") or "",
                                key=unit_key,
                                on_change=reset_semantic_approval,
                                args=(unit_approval_key,),
                            )

                            st.checkbox(
                                "Approve unit",
                                value=field_approval.get("unit") == "approved",
                                key=unit_approval_key,
                            )

                            # Percentage scale
                            percentage_key = f"{prefix}_percentage"
                            percentage_approval_key = (
                                f"{prefix}_percentage_approved"
                            )

                            percentage_default = semantic_profile.get(
                                "percentage_scale"
                            )

                            if percentage_default is None:
                                percentage_default = "Not specified"

                            if percentage_default not in percentage_options:
                                percentage_default = "Not specified"

                            st.selectbox(
                                "Percentage scale",
                                percentage_options,
                                index=percentage_options.index(
                                    percentage_default
                                ),
                                key=percentage_key,
                                on_change=reset_semantic_approval,
                                args=(percentage_approval_key,),
                            )

                            st.checkbox(
                                "Approve percentage scale",
                                value=(
                                    field_approval.get("percentage_scale")
                                    == "approved"
                                ),
                                key=percentage_approval_key,
                            )

                            # Better direction
                            direction_key = f"{prefix}_direction"
                            direction_approval_key = (
                                f"{prefix}_direction_approved"
                            )

                            direction_default = semantic_profile.get(
                                "better_direction"
                            )

                            if direction_default is None:
                                direction_default = "Not specified"

                            if direction_default not in direction_options:
                                direction_default = "Not specified"

                            st.selectbox(
                                "Better direction",
                                direction_options,
                                index=direction_options.index(
                                    direction_default
                                ),
                                key=direction_key,
                                on_change=reset_semantic_approval,
                                args=(direction_approval_key,),
                            )

                            st.checkbox(
                                "Approve better direction",
                                value=(
                                    field_approval.get("better_direction")
                                    == "approved"
                                ),
                                key=direction_approval_key,
                            )

                            # Save edited values into the catalog.
                            semantic_profile["role"] = st.session_state[role_key]

                            aggregation_value = st.session_state[
                                aggregation_key
                            ]
                            semantic_profile["default_aggregation"] = (
                                None
                                if aggregation_value == "Not set"
                                else aggregation_value
                            )

                            semantic_profile["unit"] = (
                                st.session_state[unit_key].strip() or None
                            )

                            percentage_value = st.session_state[
                                percentage_key
                            ]
                            semantic_profile["percentage_scale"] = (
                                None
                                if percentage_value in (
                                    "Not specified",
                                    "Not applicable",
                                )
                                else percentage_value
                            )

                            semantic_profile["percentage_applicability"] = (
                                "not_applicable"
                                if percentage_value == "Not applicable"
                                else "applicable"
                            )

                            direction_value = st.session_state[
                                direction_key
                            ]
                            semantic_profile["better_direction"] = (
                                None
                                if direction_value in (
                                    "Not specified",
                                    "Not applicable",
                                )
                                else direction_value
                            )

                            semantic_profile["direction_applicability"] = (
                                "not_applicable"
                                if direction_value == "Not applicable"
                                else "applicable"
                            )

                            # Validate approval before accepting it.
                            approval_values = {
                                "role": st.session_state[role_approval_key],
                                "default_aggregation": st.session_state[
                                    aggregation_approval_key
                                ],
                                "unit": st.session_state[unit_approval_key],
                                "percentage_scale": st.session_state[
                                    percentage_approval_key
                                ],
                                "better_direction": st.session_state[
                                    direction_approval_key
                                ],
                            }

                            for field_name, approved in approval_values.items():
                                value = semantic_profile.get(field_name)

                                if field_name == "percentage_scale":
                                    valid = (
                                        value is not None
                                        or percentage_value == "Not applicable"
                                    )
                                elif field_name == "better_direction":
                                    valid = (
                                        value is not None
                                        or direction_value == "Not applicable"
                                    )
                                else:
                                    valid = value is not None

                                field_approval[field_name] = (
                                    "approved"
                                    if approved and valid
                                    else "pending"
                                )

                            semantic_profile["approval_status"] = (
                                "approved"
                                if all(
                                    status == "approved"
                                    for status in field_approval.values()
                                )
                                else "pending"
                            )

                # Persist the reviewed catalog across reruns.
                st.session_state[review_catalog_key] = copy.deepcopy(
                    custom_catalog
                )
                with st.expander("View generated dataset catalog"):
                    st.json(custom_catalog)

                if active_dataset_path:
                    st.info(
                        "A custom dataset is already active. "
                        "Deactivate it before activating another dataset."
                    )

                else:
                    if st.button(
                        "Activate this dataset",
                        type="primary",
                        key="activate_custom_dataset"
                    ):
                        database_path = None
                        saved_database = None

                        try:
                            database_path = (
                                Path(__file__).resolve().parent
                                / "data"
                                / "uploaded_datasets"
                                / f"dataset_{uuid.uuid4().hex}.db"
                            )

                            saved_database = write_dataset_database(
                                custom_datasets,
                                database_path
                            )

                            if not dataset_name.strip():
                                raise ValueError("Please enter a dataset name.")

                            query_catalog = build_query_catalog(
                                custom_catalog,
                                dataset_name=dataset_name.strip(),
                                database_file=saved_database
                            )

                            dataset_id = uuid.uuid4().hex

                            register_dataset(
                                dataset_id=dataset_id,
                                name=dataset_name.strip(),
                                database_path=saved_database,
                                tables=list(custom_datasets.keys()),
                                catalog=query_catalog,
                            )

                            st.session_state["active_custom_catalog"] = query_catalog
                            st.session_state["active_custom_dataset_path"] = saved_database
                            st.session_state["active_custom_dataset_id"] = dataset_id

                            st.success(
                                "Dataset activated successfully. "
                                "It is now ready for querying."
                            )

                            st.rerun()

                        except Exception as error:
                            if saved_database:
                                failed_path = Path(saved_database)
                            elif database_path:
                                failed_path = database_path
                            else:
                                failed_path = None

                            if failed_path and failed_path.exists():
                                failed_path.unlink()

                            st.error(
                                f"Could not activate this dataset: {error}"
                            )


            except Exception as error:
                st.error(
                    f"Unable to inspect the uploaded dataset: {error}"
                )


    st.markdown("---")

    st.markdown("### About")
    st.caption(
        "An AI-powered business intelligence assistant "
        "that combines SQL analytics, RAG, and a local LLM "
        "to answer business questions in natural language."
    )

    st.markdown("### Capabilities")

    st.markdown(
        """
        **📈 Business Analytics**
        
        Revenue, orders, AOV, cancellation and refund analysis.

        **🔎 Smart Analysis**
        
        City, category, monthly and quarterly analysis.

        **📚 KPI Knowledge**
        
        Natural-language explanations of business metrics.

        **📊 Visual Analytics**
        
        Interactive tables and Plotly charts.
        """
    )

# ---------------- MAIN PAGE ----------------
# ---------------- LANDING PAGE KPI CARDS ----------------

kpis = get_landing_kpis()
available_years = sorted(kpis)
if not available_years:
    st.error("No dated order data is available yet.")
    st.stop()

current_year = available_years[-1]
previous_year = available_years[-2] if len(available_years) > 1 else None
current_kpis = kpis[current_year]
previous_kpis = kpis.get(previous_year) if previous_year is not None else None

def kpi_delta(index, percentage=False, suffix=""):
    if (
        previous_kpis is None
        or previous_kpis[index] is None
        or current_kpis[index] is None
    ):
        return "No previous-year comparison"
    previous = previous_kpis[index]
    current = current_kpis[index]
    if previous == 0:
        return "No previous-year comparison"
    change = (current - previous) / previous * 100 if percentage else current - previous
    return f"{change:+.2f}{suffix} vs {previous_year}"

st.markdown(f"### 📊 {current_year} Business Snapshot")

def display_kpi(value, formatter):
    return "N/A" if value is None else formatter(value)

kpi_cols = st.columns(5)

with kpi_cols[0]:
    st.metric(
        "Revenue",
        display_kpi(
            current_kpis[1],
            lambda value: f"{CURRENCY_SYMBOL}{value / 1_000_000:.2f}M",
        ),
        kpi_delta(1, percentage=True, suffix="%")
    )

with kpi_cols[1]:
    st.metric(
        "Orders",
        f"{current_kpis[2]:,}",
        kpi_delta(2, percentage=True, suffix="%")
    )

with kpi_cols[2]:
    st.metric(
        "AOV",
        display_kpi(
            current_kpis[3],
            lambda value: f"{CURRENCY_SYMBOL}{value:,.2f}",
        ),
        kpi_delta(3, percentage=True, suffix="%")
    )

with kpi_cols[3]:
    st.metric(
        "Cancellation",
        f"{current_kpis[4]:.2f}%",
        kpi_delta(4, suffix=" pp"),
        delta_color="inverse"
    )


with kpi_cols[4]:
    st.metric(
        "Refund",
        f"{current_kpis[5]:.2f}%",
        kpi_delta(5, suffix=" pp"),
        delta_color="inverse"
    )


st.markdown("---")
st.markdown(
    "## 💬 Ask Your Business Question"
)

st.markdown(
    "Ask questions about revenue, orders, customers, "
    "AOV, cancellations, refunds, cities, categories, "
    "and business performance."
)

if "resume_question_text" in st.session_state:
    st.session_state["question_input"] = st.session_state.pop(
        "resume_question_text"
    )

question = st.text_input(
    "Your question",
    placeholder=f"e.g. What was the business performance in March {current_year}?",
    label_visibility="collapsed",
    key="question_input"
)

st.markdown("**Quick Analysis**")

def run_quick_question(prompt):
    st.session_state.question_input = prompt
    st.session_state.quick_submit = True


st.markdown("**💰 Revenue & Performance**")

revenue_cols = st.columns(3)

with revenue_cols[0]:
    st.button(
        f"Compare {previous_year} vs {current_year}" if previous_year else "Compare years",
        on_click=run_quick_question,
        args=(
            f"How did revenue change from {previous_year} to {current_year}?"
            if previous_year else "Compare revenue across available years",
        ),
        use_container_width=True
    )

with revenue_cols[1]:
    st.button(
        "Monthly Revenue",
        on_click=run_quick_question,
        args=(f"Show monthly revenue for {current_year}",),
        use_container_width=True
    )

with revenue_cols[2]:
    st.button(
        "Revenue by City",
        on_click=run_quick_question,
        args=(f"Show revenue by city for {current_year}",),
        use_container_width=True
    )


st.markdown("**👥 Customers & Categories**")

customer_cols = st.columns(3)

with customer_cols[0]:
    st.button(
        "Top 5 Customers",
        on_click=run_quick_question,
        args=(f"Show the top 5 customers by revenue in {current_year}",),
        use_container_width=True
    )

with customer_cols[1]:
    st.button(
        "Revenue by Category",
        on_click=run_quick_question,
        args=(f"Show revenue by category for {current_year}",),
        use_container_width=True
    )

with customer_cols[2]:
    st.button(
        "Cancellation by City",
        on_click=run_quick_question,
        args=(f"Show cancellation rate by city for {current_year}",),
        use_container_width=True
    )


st.markdown("**📚 Definitions & KPIs**")

definition_cols = st.columns(3)

with definition_cols[0]:
    st.button(
        "What is AOV?",
        on_click=run_quick_question,
        args=("What is average order value?",),
        use_container_width=True
    )

with definition_cols[1]:
    st.button(
        "What is Cancellation Rate?",
        on_click=run_quick_question,
        args=("What is cancellation rate?",),
        use_container_width=True
    )

with definition_cols[2]:
    st.button(
        "What is Completed Revenue?",
        on_click=run_quick_question,
        args=("Explain completed revenue.",),
        use_container_width=True
    )


quick_submit = st.session_state.pop("quick_submit", False)

if (
    st.button("Ask")
    or quick_submit
    or st.session_state.pop("resume_question", False)
):
    if not question.strip():
        st.warning("Please enter a question.")

    else:

        with st.spinner("Analyzing..."):
            try:
                active_catalog = st.session_state.get("active_custom_catalog")
                analysis = analyze_question(
                    question,
                    provider=selected_llm_provider,
                    catalog=active_catalog,
                    selected_date_role=st.session_state.get(
                        "selected_date_role"
                    ),
                )
            except Exception as e:
                st.error(
                    f"Unable to complete the analysis with "
                    f"{selected_llm_provider.title()}. Check that the provider is configured "
                    "and available, then try again."
                )
                with st.expander("Technical details"):
                    st.code(redact_diagnostics(e))
                st.stop()

        if analysis:
            clarification_requests = (
                analysis.clarification_requests or []
            )

            date_requests = [
                request
                for request in clarification_requests
                if request.get("type") == "date_role"
            ]

            semantic_requests = [
                request
                for request in clarification_requests
                if request.get("type") != "date_role"
            ]

            if date_requests:
                st.session_state[
                    "pending_date_clarification"
                ] = date_requests[0]

                st.session_state[
                    "pending_date_question"
                ] = question

                st.rerun()

            if semantic_requests:
                st.session_state[
                    "pending_semantic_clarifications"
                ] = semantic_requests

                st.session_state[
                    "pending_semantic_question"
                ] = question

                st.rerun()

            route = analysis.route.upper()

            st.session_state.pop("selected_date_role", None)

            generated_sql = analysis.sql
            answer = analysis.answer
            business_insight = analysis.insight
            if route == "SQL":
                if active_catalog is not None:
                    st.caption(
                        f"Source: custom dataset ({active_catalog.get('dataset_id', 'uploaded dataset')}) "
                        f"· Query method: {analysis.sql_method}."
                    )
                elif analysis.sql_method == "llm":
                    st.caption(
                        f"Source: business database analytics · "
                        f"SQL drafted with {selected_llm_provider.title()} and validated."
                    )
                else:
                    st.caption(
                        "Source: business database analytics · "
                        "Predefined SQL route."
                    )
            elif route == "RAG":
                st.caption("Source: project documents.")
            elif route == "SQL + RAG":
                st.caption("Source: business database analytics and project documents.")
            elif route == "FALLBACK":
                st.caption("Source: assistant scope guidance; no database or document answer was generated.")

            if generated_sql:
                with st.expander("How was this calculated?"):
                    st.code(generated_sql, language="sql")

            download_data = None
            st.subheader("Answer")

            if analysis.columns is not None:
                table_data = [dict(zip(analysis.columns, row)) for row in (analysis.rows or [])]
                if table_data:
                    download_data = table_data
                    st.dataframe(format_result_table(table_data), use_container_width=True, hide_index=True)
                else:
                    st.info("No matching data was found.")
                if route == "SQL + RAG" and answer and "\n\n" in answer:
                    st.markdown(answer.split("\n\n", 1)[1])
            elif route in ("RAG", "FALLBACK"):
                st.markdown(answer)
            elif not answer:
                st.warning("I couldn't generate an answer for that question.")
            else:
                st.markdown(answer)


            # Keep a chart beside the result it explains.
            if analysis.chart_spec and analysis.rows:
                chart = analysis.chart_spec
                chart_data = [
                    dict(zip(analysis.columns or [], row))
                    for row in analysis.rows
                ]
                chart_frame = pd.DataFrame(chart_data)

                if chart["type"] == "comparison":
                    st.subheader("Visualization")

                    if chart["x"] and chart["x"] in chart_frame:
                        comparison_frame = chart_frame.set_index(
                            chart["x"]
                        )[chart["columns"]]
                    else:
                        result_row = analysis.rows[0]
                        values = {
                            label: result_row[analysis.columns.index(column)]
                            for label, column in zip(
                                chart["labels"], chart["columns"]
                            )
                        }
                        comparison_frame = pd.DataFrame(
                            {chart["metric"]: values.values()},
                            index=values.keys()
                        )

                    st.bar_chart(
                        comparison_frame,
                        use_container_width=True
                    )

                elif chart["x"] in chart_frame and chart["y"] in chart_frame:
                    st.subheader("Visualization")

                    # Detect an additional categorical dimension for multi-series charts.
                    series_dimensions = [
                        column
                        for column in chart_frame.columns
                        if column not in (chart["x"], chart["y"])
                        and not pd.api.types.is_numeric_dtype(chart_frame[column])
                    ]

                    if series_dimensions:
                        series_column = series_dimensions[0]

                        chart_pivot = chart_frame.pivot_table(
                            index=chart["x"],
                            columns=series_column,
                            values=chart["y"],
                            aggfunc="sum"
                        ).sort_index()

                        if chart["type"] == "line":
                            st.line_chart(
                                chart_pivot,
                                use_container_width=True
                            )
                        else:
                            st.bar_chart(
                                chart_pivot,
                                use_container_width=True
                            )

                    else:
                        chart_frame = chart_frame.set_index(chart["x"])

                        if chart["type"] == "line":
                            st.line_chart(
                                chart_frame[[chart["y"]]],
                                use_container_width=True
                            )
                        else:
                            st.bar_chart(
                                chart_frame[[chart["y"]]],
                                use_container_width=True
                            )





            if business_insight and business_insight.strip():
                # Do not show analytical takeaways for definition questions.
                is_definition_question = any(
                    phrase in question.lower()
                    for phrase in (
                        "what is aov",
                        "what is average order value",
                        "explain average order value",
                        "what is cancellation rate",
                        "explain cancellation rate",
                        "what is completed revenue",
                        "explain completed revenue",
                    )
                )

                if not is_definition_question:
                    st.markdown("### 💡 Key Takeaway")
                    st.info(format_business_insight(business_insight))

            # ---------------- CSV DOWNLOAD ----------------

            if download_data:
                csv_data = create_csv_download(
                    download_data
                )

                if csv_data:
                    st.download_button(
                        "⬇️ Download CSV",
                        data=csv_data,
                        file_name="business_analysis.csv",
                        mime="text/csv"
                    )

# ---------------- PENDING DATE CLARIFICATION ----------------

pending_date_request = st.session_state.get(
    "pending_date_clarification"
)

if pending_date_request:
    st.subheader("Date Field Confirmation")

    st.info(pending_date_request["question"])

    date_options = pending_date_request["options"]

    with st.form("date_clarification_form"):
        selected_date = st.selectbox(
            "Select the date field",
            options=date_options,
            format_func=lambda option: (
                f"{option['table']}.{option['column']}"
            ),
        )

        date_submitted = st.form_submit_button(
            "Confirm and continue",
            type="primary",
        )

    if date_submitted:
        original_question = st.session_state.get(
            "pending_date_question",
            "",
        )

        st.session_state["selected_date_role"] = {
            "table": selected_date["table"],
            "column": selected_date["column"],
        }

        st.session_state["resume_question_text"] = original_question

        st.session_state.pop(
            "pending_date_clarification",
            None,
        )

        st.session_state.pop(
            "pending_date_question",
            None,
        )

        st.session_state["resume_question"] = True

        st.rerun()

# ---------------- PENDING SEMANTIC CLARIFICATION ----------------

pending_requests = st.session_state.get(
    "pending_semantic_clarifications"
)

if pending_requests:
    st.subheader("Column Meaning Confirmation")

    st.info(
        "Before running this analysis, please confirm "
        "the meaning of the following columns."
    )

    clarification_selections = {}

    with st.form("semantic_clarification_form"):

        for index, request in enumerate(pending_requests):
            st.markdown(
                f"**{request['table']}.{request['column']}**"
            )

            st.caption(request["question"])

            clarification_selections[index] = st.selectbox(
                "Select the correct role",
                options=request["options"],
                index=(
                    request["options"].index(
                        request["suggested_role"]
                    )
                    if request["suggested_role"] in request["options"]
                    else 0
                ),
                key=f"clarification_role_{index}",
            )

        submitted = st.form_submit_button(
            "Confirm and continue",
            type="primary",
        )

    if submitted:
        try:
            updated_catalog = copy.deepcopy(
                st.session_state["active_custom_catalog"]
            )

            dataset_id = st.session_state.get(
                "active_custom_dataset_id"
            )

            if not dataset_id:
                raise ValueError(
                    "No active custom dataset was found."
                )

            for index, request in enumerate(pending_requests):
                apply_semantic_clarification(
                    updated_catalog,
                    request["table"],
                    request["column"],
                    clarification_selections[index],
                )

            updated_record = update_dataset_catalog(
                dataset_id,
                updated_catalog,
            )

            st.session_state[
                "active_custom_catalog"
            ] = updated_record["catalog"]

            st.session_state.pop(
                "pending_semantic_clarifications",
                None,
            )

            st.session_state.pop(
                "pending_semantic_question",
                None,
            )

            st.session_state["resume_question"] = True

            st.rerun()

        except Exception as error:
            st.error(
                f"Could not save the clarification: {error}"
            )

# ---------------- CALCULATED METRICS MANAGEMENT ----------------

active_catalog = st.session_state.get("active_custom_catalog")
active_dataset_id = st.session_state.get("active_custom_dataset_id")

if active_catalog and active_dataset_id:

    st.markdown("---")
    st.subheader("Calculated Metrics")

    st.caption(
        "Create custom business metrics and review them before "
        "they become available for analytics."
    )

    # Identify tables containing approved numeric measures.
    eligible_tables = {}

    for table_name, table_definition in active_catalog.get("tables", {}).items():
        approved_columns = []

        columns = table_definition.get("columns", {})
        semantic_profiles = table_definition.get("semantic_profiles", {})

        for column_name, data_type in columns.items():
            semantic_profile = semantic_profiles.get(column_name, {})

            if (
                data_type in ("integer", "number", "float", "numeric")
                and semantic_profile.get("role") == "measure"
                and semantic_profile.get("field_approval", {}).get("role") == "approved"
            ):
                approved_columns.append(column_name)

        if approved_columns:
            eligible_tables[table_name] = approved_columns

    # ---------------- CREATE METRIC ----------------

    with st.expander("Create a calculated metric", expanded=False):

        if not eligible_tables:
            st.warning(
                "No approved numeric measures are available. "
                "Approve numeric measure columns in the dataset "
                "before creating calculated metrics."
            )

        else:

            selected_table = st.selectbox(
                "Select table",
                options=list(eligible_tables.keys()),
                key="calculated_metric_table",
            )

            available_columns = eligible_tables[selected_table]

            st.caption(
                "Available measures: "
                + ", ".join(available_columns)
            )

            with st.form("create_calculated_metric_form"):

                metric_name = st.text_input(
                    "Metric name",
                    placeholder="gross_profit",
                )

                metric_description = st.text_input(
                    "Description",
                    placeholder="Revenue minus cost",
                )

                expression = st.text_input(
                    "Calculation expression",
                    placeholder="revenue - cost",
                )

                aggregation = st.selectbox(
                    "Aggregation",
                    options=["sum", "avg", "min", "max"],
                    format_func=lambda value: value.upper(),
                )

                create_metric = st.form_submit_button(
                    "Create metric",
                    type="primary",
                )

            if create_metric:

                try:
                    updated_catalog = copy.deepcopy(active_catalog)

                    add_calculated_metric(
                        catalog=updated_catalog,
                        metric_name=metric_name.strip(),
                        table_name=selected_table,
                        expression=expression.strip(),
                        aggregation=aggregation,
                        description=metric_description.strip() or None,
                    )

                    updated_record = update_dataset_catalog(
                        active_dataset_id,
                        updated_catalog,
                    )

                    st.session_state[
                        "active_custom_catalog"
                    ] = updated_record["catalog"]

                    st.success(
                        f"Metric '{metric_name.strip()}' created "
                        "and submitted for approval."
                    )

                    st.rerun()

                except Exception as error:
                    st.error(f"Could not create metric: {error}")


    # ---------------- CREATE CONDITIONAL METRIC ----------------

    with st.expander("Create a conditional metric", expanded=False):

        metric_tables = list(active_catalog.get("tables", {}).keys())

        if not metric_tables:
            st.warning("No tables are available in this dataset.")

        else:
            # Keep table selection OUTSIDE the form.
            # This allows Streamlit to rerun when the table changes.
            conditional_table = st.selectbox(
                "Select table",
                options=metric_tables,
                key="conditional_metric_table",
            )

            conditional_columns = list(
                active_catalog["tables"][conditional_table]
                .get("columns", {})
                .keys()
            )

            if not conditional_columns:
                st.warning("No columns are available in this table.")

            else:
                with st.form("create_conditional_metric_form"):

                    conditional_name = st.text_input(
                        "Metric name",
                        placeholder="completed_revenue",
                    )

                    conditional_description = st.text_input(
                        "Description",
                        placeholder="Revenue from completed orders",
                    )

                    conditional_column = st.selectbox(
                        "Column to aggregate",
                        options=conditional_columns,
                        key=f"conditional_metric_column_{conditional_table}",
                    )

                    conditional_aggregation = st.selectbox(
                        "Aggregation",
                        options=[
                            "count",
                            "count_distinct",
                            "sum",
                            "avg",
                            "min",
                            "max",
                        ],
                        format_func=lambda value: value.upper(),
                    )

                    condition_column = st.selectbox(
                        "Condition column",
                        options=conditional_columns,
                        key=f"conditional_condition_column_{conditional_table}",
                    )

                    condition_operator = st.selectbox(
                        "Condition",
                        options=["eq", "is_not_null"],
                        format_func=lambda value: (
                            "Equals" if value == "eq"
                            else "Is not null"
                        ),
                    )

                    condition_value = st.text_input(
                        "Condition value",
                        placeholder="Completed",
                    )

                    create_conditional = st.form_submit_button(
                        "Create conditional metric",
                        type="primary",
                    )

                if create_conditional:

                    try:
                        updated_catalog = copy.deepcopy(active_catalog)

                        add_conditional_metric(
                            catalog=updated_catalog,
                            metric_name=conditional_name.strip(),
                            table_name=conditional_table,
                            column_name=conditional_column,
                            aggregation=conditional_aggregation,
                            condition_column=condition_column,
                            condition_operator=condition_operator,
                            condition_value=(
                                condition_value.strip()
                                if condition_operator == "eq"
                                else None
                            ),
                            description=(
                                conditional_description.strip() or None
                            ),
                        )

                        updated_record = update_dataset_catalog(
                            active_dataset_id,
                            updated_catalog,
                        )

                        st.session_state[
                            "active_custom_catalog"
                        ] = updated_record["catalog"]

                        st.success(
                            f"Conditional metric '{conditional_name.strip()}' "
                            "created and submitted for approval."
                        )

                        st.rerun()

                    except Exception as error:
                        st.error(
                            f"Could not create conditional metric: {error}"
                        )


    # ---------------- CREATE RATIO METRIC ----------------

    with st.expander("Create a ratio metric", expanded=False):

        available_ratio_metrics = [
            name
            for name, definition in active_catalog.get("metrics", {}).items()
            if definition.get("approval_status") in (None, "approved")
        ]

        if len(available_ratio_metrics) < 2:
            st.info(
                "At least two approved metrics are required "
                "to create a ratio metric."
            )

        else:
            with st.form("create_ratio_metric_form"):

                ratio_name = st.text_input(
                    "Metric name",
                    placeholder="average_order_value",
                )

                ratio_description = st.text_input(
                    "Description",
                    placeholder="Revenue per completed order",
                )

                numerator = st.selectbox(
                    "Numerator",
                    options=available_ratio_metrics,
                )

                denominator = st.selectbox(
                    "Denominator",
                    options=available_ratio_metrics,
                    index=1,
                )

                multiplier = st.number_input(
                    "Multiplier",
                    min_value=0.000001,
                    value=1.0,
                    step=1.0,
                )

                rounding = st.number_input(
                    "Decimal places",
                    min_value=0,
                    max_value=10,
                    value=2,
                    step=1,
                )

                create_ratio = st.form_submit_button(
                    "Create ratio metric",
                    type="primary",
                )

            if create_ratio:

                try:
                    updated_catalog = copy.deepcopy(active_catalog)

                    add_ratio_metric(
                        catalog=updated_catalog,
                        metric_name=ratio_name.strip(),
                        numerator=numerator,
                        denominator=denominator,
                        multiplier=multiplier,
                        rounding=rounding,
                        description=ratio_description.strip() or None,
                    )

                    updated_record = update_dataset_catalog(
                        active_dataset_id,
                        updated_catalog,
                    )

                    st.session_state[
                        "active_custom_catalog"
                    ] = updated_record["catalog"]

                    st.success(
                        f"Ratio metric '{ratio_name.strip()}' "
                        "created and submitted for approval."
                    )

                    st.rerun()

                except Exception as error:
                    st.error(
                        f"Could not create ratio metric: {error}"
                    )

    # ---------------- REVIEW METRICS ----------------

    calculated_metrics = {
        name: definition
        for name, definition in active_catalog.get("metrics", {}).items()
        if definition.get("approval_status") in (
            "pending",
            "approved",
            "rejected",
        )
    }

    if calculated_metrics:

        st.markdown("### Metric Review")

        pending_metrics = {
            name: definition
            for name, definition in calculated_metrics.items()
            if definition.get("approval_status") == "pending"
        }

        if pending_metrics:

            st.info(
                f"{len(pending_metrics)} metric(s) awaiting approval."
            )

            for metric_name, definition in pending_metrics.items():

                with st.container(border=True):

                    st.markdown(f"**{metric_name}**")

                    st.caption(
                        definition.get("description", "")
                    )

                    st.write("Metric definition:")

                    st.json(definition)

                    approve_col, reject_col = st.columns(2)

                    with approve_col:

                        if st.button(
                            "Approve",
                            key=f"approve_metric_{metric_name}",
                            type="primary",
                            use_container_width=True,
                        ):

                            try:
                                updated_catalog = copy.deepcopy(
                                    active_catalog
                                )

                                approve_calculated_metric(
                                    updated_catalog,
                                    metric_name,
                                )

                                updated_record = update_dataset_catalog(
                                    active_dataset_id,
                                    updated_catalog,
                                )

                                st.session_state[
                                    "active_custom_catalog"
                                ] = updated_record["catalog"]

                                st.success(
                                    f"'{metric_name}' approved."
                                )

                                st.rerun()

                            except Exception as error:
                                st.error(
                                    f"Approval failed: {error}"
                                )

                    with reject_col:

                        if st.button(
                            "Reject",
                            key=f"reject_metric_{metric_name}",
                            use_container_width=True,
                        ):

                            try:
                                updated_catalog = copy.deepcopy(
                                    active_catalog
                                )

                                reject_calculated_metric(
                                    updated_catalog,
                                    metric_name,
                                )

                                updated_record = update_dataset_catalog(
                                    active_dataset_id,
                                    updated_catalog,
                                )

                                st.session_state[
                                    "active_custom_catalog"
                                ] = updated_record["catalog"]

                                st.success(
                                    f"'{metric_name}' rejected."
                                )

                                st.rerun()

                            except Exception as error:
                                st.error(
                                    f"Rejection failed: {error}"
                                )

        else:
            st.success("No metrics are awaiting approval.")

        # ---------------- ALL CALCULATED METRICS ----------------

        with st.expander("View all calculated metrics"):

            for metric_name, definition in calculated_metrics.items():

                status = definition.get(
                    "approval_status",
                    "unknown",
                )

                st.markdown(f"**{metric_name}**")

                st.caption(
                    f"Status: {status.upper()} | "
                    f"Aggregation: {definition.get('aggregation', '').upper()}"
                )

                st.write(definition.get("description", ""))

                st.divider()

    else:
        st.info("No calculated metrics have been created yet.")
