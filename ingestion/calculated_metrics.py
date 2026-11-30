
"""Safely validate arithmetic expressions for calculated BI metrics."""

import ast
import math


_ALLOWED_BINARY_OPERATORS = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
)

_ALLOWED_UNARY_OPERATORS = (
    ast.UAdd,
    ast.USub,
)

_MAX_EXPRESSION_LENGTH = 500
_MAX_AST_NODES = 100
_MAX_AST_DEPTH = 25


def validate_calculated_expression(expression, allowed_columns):
    """
    Validate a calculated metric expression.

    allowed_columns must contain only numeric columns whose semantic
    role and aggregation definitions have been approved.

    Returns the original expression and its referenced columns.
    Does not execute or evaluate the expression.
    """

    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Expression must be a non-empty string.")

    expression = expression.strip()

    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ValueError("Expression is too long.")

    if not isinstance(allowed_columns, (set, list, tuple)):
        raise ValueError("Allowed columns must be a set, list, or tuple.")

    allowed_columns = set(allowed_columns)

    if not all(
        isinstance(column, str) and column.isidentifier()
        for column in allowed_columns
    ):
        raise ValueError("Allowed column names must be valid identifiers.")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError("Invalid arithmetic expression.") from error

    nodes = list(ast.walk(tree))

    if len(nodes) > _MAX_AST_NODES:
        raise ValueError("Expression contains too many elements.")

    referenced_columns = []

    def inspect_node(node, depth=0):
        if depth > _MAX_AST_DEPTH:
            raise ValueError("Expression is too deeply nested.")

        if isinstance(node, ast.Expression):
            inspect_node(node.body, depth + 1)
            return

        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BINARY_OPERATORS):
                raise ValueError("Unsupported arithmetic operator.")

            inspect_node(node.left, depth + 1)
            inspect_node(node.right, depth + 1)

            if (
                isinstance(node.op, ast.Div)
                and isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, (int, float))
                and not isinstance(node.right.value, bool)
                and node.right.value == 0
            ):
                raise ValueError("Division by a constant zero is not allowed.")

            return

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARY_OPERATORS):
                raise ValueError("Unsupported unary operator.")

            inspect_node(node.operand, depth + 1)
            return

        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                raise ValueError("Invalid column reference.")

            if node.id not in allowed_columns:
                raise ValueError(
                    f"Column '{node.id}' is not an approved numeric column."
                )

            referenced_columns.append(node.id)
            return

        if isinstance(node, ast.Constant):
            value = node.value

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Only numeric constants are allowed.")

            if not math.isfinite(value):
                raise ValueError("Numeric constants must be finite.")

            return

        raise ValueError(
            f"Unsupported expression element: {type(node).__name__}"
        )

    inspect_node(tree)

    if not referenced_columns:
        raise ValueError(
            "A calculated metric must reference at least one column."
        )

    return {
        "expression": expression,
        "columns": list(dict.fromkeys(referenced_columns)),
    }

def compile_calculated_expression(expression, table_name, catalog):
    """
    Compile a validated arithmetic expression into safe SQL.

    Only numeric columns explicitly approved as measures are allowed.
    All referenced columns must belong to the same table.
    """

    if not isinstance(catalog, dict):
        raise ValueError("Catalog must be a dictionary.")

    tables = catalog.get("tables", {})
    table = tables.get(table_name)

    if not isinstance(table, dict):
        raise ValueError(f"Unknown table: {table_name}")

    alias = table.get("alias")

    if not isinstance(alias, str) or not alias.isidentifier():
        raise ValueError("Table alias is missing or invalid.")

    column_types = table.get("columns", {})
    semantic_profiles = table.get("semantic_profiles", {})

    if not isinstance(column_types, dict):
        raise ValueError("Table column definitions are invalid.")

    if not isinstance(semantic_profiles, dict):
        raise ValueError("Table semantic profiles are invalid.")

    allowed_columns = set()

    for column_name, data_type in column_types.items():
        if data_type not in ("integer", "number"):
            continue

        profile = semantic_profiles.get(column_name, {})
        approvals = profile.get("field_approval", {})

        if (
            profile.get("role") == "measure"
            and approvals.get("role") == "approved"
        ):
            allowed_columns.add(column_name)

    validated = validate_calculated_expression(
        expression,
        allowed_columns,
    )

    tree = ast.parse(expression, mode="eval")

    def compile_node(node):
        if isinstance(node, ast.Expression):
            return compile_node(node.body)

        if isinstance(node, ast.Name):
            escaped_column = node.id.replace('"', '""')
            return f'{alias}."{escaped_column}"'

        if isinstance(node, ast.Constant):
            return repr(node.value)

        if isinstance(node, ast.UnaryOp):
            operand = compile_node(node.operand)

            if isinstance(node.op, ast.USub):
                return f"(-{operand})"

            if isinstance(node.op, ast.UAdd):
                return f"(+{operand})"

        if isinstance(node, ast.BinOp):
            left = compile_node(node.left)
            right = compile_node(node.right)

            operators = {
                ast.Add: "+",
                ast.Sub: "-",
                ast.Mult: "*",
                ast.Div: "/",
            }

            operator = operators[type(node.op)]

            if isinstance(node.op, ast.Div):
                right = f"NULLIF(({right}), 0)"

            return f"({left} {operator} {right})"

        raise ValueError("Unsupported expression element.")

    sql_expression = compile_node(tree)

    return {
        "sql": sql_expression,
        "columns": validated["columns"],
        "table": table_name,
    }
def add_calculated_metric(
    catalog,
    metric_name,
    table_name,
    expression,
    aggregation,
    description=None,
):
    """
    Validate and register a calculated metric in the dataset catalog.

    The metric remains pending until the user approves its definition
    and aggregation.
    """

    if not isinstance(catalog, dict):
        raise ValueError("Catalog must be a dictionary.")

    if not isinstance(metric_name, str) or not metric_name.isidentifier():
        raise ValueError(
            "Metric name must be a valid identifier, such as gross_profit."
        )

    if aggregation not in ("sum", "avg", "min", "max"):
        raise ValueError(
            "Aggregation must be one of: sum, avg, min, max."
        )

    metrics = catalog.get("metrics")

    if not isinstance(metrics, dict):
        raise ValueError("Catalog metrics section is missing or invalid.")

    if metric_name in metrics:
        raise ValueError(
            f"Metric already exists: {metric_name}"
        )

    compiled = compile_calculated_expression(
        expression=expression,
        table_name=table_name,
        catalog=catalog,
    )

    metric_definition = {
        "description": description or metric_name.replace("_", " ").title(),
        "calculation": "expression",
        "expression": expression,
        "table": table_name,
        "columns": compiled["columns"],
        "aggregation": aggregation,
        "approval_status": "pending",
    }

    metrics[metric_name] = metric_definition
    return metric_definition


def approve_calculated_metric(catalog, metric_name):
    """Approve a pending calculated metric."""

    metrics = catalog.get("metrics", {})
    metric = metrics.get(metric_name)

    if not metric:
        raise ValueError(f"Metric not found: {metric_name}")

    if metric.get("approval_status") != "pending":
        raise ValueError("Only pending metrics can be approved.")

    metric["approval_status"] = "approved"

    return metric


def reject_calculated_metric(catalog, metric_name):
    """Reject a pending calculated metric."""

    metrics = catalog.get("metrics", {})
    metric = metrics.get(metric_name)

    if not metric:
        raise ValueError(f"Metric not found: {metric_name}")

    if metric.get("approval_status") != "pending":
        raise ValueError("Only pending metrics can be rejected.")

    metric["approval_status"] = "rejected"

    return metric
    return catalog