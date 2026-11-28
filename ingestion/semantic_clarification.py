
"""Identify unresolved semantic definitions used by a query plan."""


def get_semantic_clarifications(plan, catalog):
    """
    Return clarification requests for metrics whose column roles
    have not yet been approved.
    """

    if not isinstance(plan, dict):
        raise ValueError("Query plan must be a dictionary.")

    if not isinstance(catalog, dict):
        raise ValueError("Catalog must be a dictionary.")

    metrics = plan.get("metrics", [])

    if not isinstance(metrics, list):
        raise ValueError("Query plan metrics must be a list.")

    catalog_metrics = catalog.get("metrics", {})
    tables = catalog.get("tables", {})

    if not isinstance(catalog_metrics, dict):
        raise ValueError("Catalog metrics must be a dictionary.")

    if not isinstance(tables, dict):
        raise ValueError("Catalog tables must be a dictionary.")

    clarifications = []
    seen_columns = set()

    for metric_name in metrics:
        metric = catalog_metrics.get(metric_name)

        if not isinstance(metric, dict):
            continue

        aggregation = metric.get("aggregation")

        if aggregation not in ("sum", "avg", "min", "max"):
            continue

        table_name = metric.get("table")
        column_name = metric.get("column")

        table = tables.get(table_name, {})

        if not isinstance(table, dict):
            continue

        profiles = table.get("semantic_profiles", {})

        if not isinstance(profiles, dict):
            continue

        profile = profiles.get(column_name, {})

        if not isinstance(profile, dict):
            continue

        approvals = profile.get("field_approval", {})

        if not isinstance(approvals, dict):
            continue

        if approvals.get("role") != "pending":
            continue

        column_key = (table_name, column_name)

        if column_key in seen_columns:
            continue

        seen_columns.add(column_key)

        clarifications.append({
            "table": table_name,
            "column": column_name,
            "metric": metric_name,
            "aggregation": aggregation,
            "suggested_role": profile.get("role"),
            "confidence": profile.get("confidence"),
            "question": (
                f"Should '{column_name}' in table '{table_name}' "
                "be treated as a measure, an identifier, "
                "or a dimension?"
            ),
            "options": ["measure", "id", "dimension"],
        })

    return clarifications
def apply_semantic_clarification(
    catalog,
    table_name,
    column_name,
    confirmed_role,
):
    """Save a user-confirmed semantic role in the dataset catalog."""

    allowed_roles = {
        "measure",
        "dimension",
        "id",
        "date",
    }

    if not isinstance(catalog, dict):
        raise ValueError("Catalog must be a dictionary.")

    if confirmed_role not in allowed_roles:
        raise ValueError("Unsupported semantic role.")

    tables = catalog.get("tables", {})
    table = tables.get(table_name)

    if not isinstance(table, dict):
        raise ValueError(f"Unknown table: {table_name}")

    profiles = table.get("semantic_profiles", {})
    profile = profiles.get(column_name)

    if not isinstance(profile, dict):
        raise ValueError(
            f"No semantic profile found for {table_name}.{column_name}."
        )

    approvals = profile.setdefault("field_approval", {})

    if not isinstance(approvals, dict):
        raise ValueError("Semantic field approvals are invalid.")

    profile["role"] = confirmed_role
    approvals["role"] = "approved"

    return catalog