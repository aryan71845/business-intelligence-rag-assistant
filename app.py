import streamlit as st
import pandas as pd
import os
import sqlite3
import csv
import io
import re

from query_pipeline import analyze_question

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
    con = sqlite3.connect(DB_PATH)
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

if st.button("Ask") or quick_submit:
    if not question.strip():
        st.warning("Please enter a question.")

    else:

        with st.spinner("Analyzing..."):
            try:
                analysis = analyze_question(question, provider=selected_llm_provider)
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
            route = analysis.route.upper()
            generated_sql = analysis.sql
            answer = analysis.answer
            business_insight = analysis.insight
            if route == "SQL":
                if analysis.sql_method == "llm":
                    st.caption(f"Source: business database analytics · SQL drafted with {selected_llm_provider.title()} and validated.")
                else:
                    st.caption("Source: business database analytics. This route does not call the selected AI provider.")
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

            # Keep a chart beside the result it explains, before takeaways/downloads.
            if analysis.chart_spec and analysis.rows:
                chart = analysis.chart_spec
                chart_data = [dict(zip(analysis.columns or [], row)) for row in analysis.rows]
                chart_frame = pd.DataFrame(chart_data)
                if chart["type"] == "comparison":
                    st.subheader("Visualization")
                    if chart["x"] and chart["x"] in chart_frame:
                        comparison_frame = chart_frame.set_index(chart["x"])[chart["columns"]]
                    else:
                        result_row = analysis.rows[0]
                        values = {
                            label: result_row[analysis.columns.index(column)]
                            for label, column in zip(chart["labels"], chart["columns"])
                        }
                        comparison_frame = pd.DataFrame(
                            {chart["metric"]: values.values()}, index=values.keys()
                        )
                    st.bar_chart(comparison_frame, use_container_width=True)
                elif chart["x"] in chart_frame and chart["y"] in chart_frame:
                    st.subheader("Visualization")
                    chart_frame = chart_frame.set_index(chart["x"])
                    if chart["type"] == "line":
                        st.line_chart(chart_frame[[chart["y"]]], use_container_width=True)
                    else:
                        st.bar_chart(chart_frame[[chart["y"]]], use_container_width=True)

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

