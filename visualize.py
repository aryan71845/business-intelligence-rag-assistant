import json
import pandas as pd
import plotly.express as px
import sys
import re

with open("sql_result.json", "r") as file:
    data = json.load(file)

df = pd.DataFrame(data)

if "month" in df.columns:
    group_column = "month"
    metric_columns = [
        col for col in df.columns
        if col != "month"
        and col.lower() not in ["title", "name"]
    ]
else:
    group_column = df.columns[0]
    metric_columns = [
        col for col in df.columns[1:]
        if col.lower() not in ["title", "name"]
    ]

value_column = metric_columns[0]

column_lower = value_column.lower()
group_lower = group_column.lower()

if "average_order_value" in column_lower or "aov" in column_lower:
    metric_name = "Average Order Value"
elif "count" in column_lower or "order" in column_lower:
    metric_name = "Orders"
elif "revenue" in column_lower or "sum" in column_lower:
    metric_name = "Completed Revenue"
else:
    metric_name = value_column.replace("_", " ").title()

group_name = group_column.replace("_", " ").title()

# Detect chart type from the result structure first,
# then use the user's question as a fallback.
question = " ".join(sys.argv[1:]).lower()

has_anomaly_column = "anomaly_type" in df.columns
has_month_column = "month" in df.columns

comparison_columns = [
    col for col in metric_columns
    if re.fullmatch(r"(?:revenue|aov)_20\d{2}", col.lower())
]

if has_anomaly_column:
    chart_mode = "anomaly"

elif len(comparison_columns) == 2:
    chart_mode = "comparison"

elif has_month_column:
    chart_mode = "line"

elif (
    "pie" in question
    or "share" in question
    or "percentage of" in question
    or "proportion" in question
):
    chart_mode = "pie"

elif (
    "line" in question
    or "month" in group_lower
    or "date" in group_lower
):
    chart_mode = "line"

else:
    chart_mode = "bar"

if chart_mode == "pie":
    fig = px.pie(
        df,
        names=group_column,
        values=value_column,
        title=f"{metric_name} by {group_name}"
    )

elif chart_mode == "anomaly":
    fig = px.bar(
        df,
        x=group_column,
        y=value_column,
        title=f"{metric_name} Anomalies by {group_name}",
        labels={
            group_column: group_name,
            value_column: metric_name
        }
    )

elif chart_mode == "line":
    fig = px.line(
        df,
        x=group_column,
        y=value_column,
        title=f"{metric_name} by {group_name}",
        markers=True,
        labels={
            group_column: group_name,
            value_column: metric_name
        }
    )
    peak_index = df[value_column].idxmax()
    trough_index = df[value_column].idxmin()

    fig.add_scatter(
        x=[df.loc[peak_index, group_column]],
        y=[df.loc[peak_index, value_column]],
        mode="markers+text",
        marker=dict(color="#00CC96", size=10),
        text=["Peak"],
        textposition="top center",
        name="Peak"
    )

    fig.add_scatter(
        x=[df.loc[trough_index, group_column]],
        y=[df.loc[trough_index, value_column]],
        mode="markers+text",
        marker=dict(color="#EF553B", size=10),
        text=["Lowest"],
        textposition="bottom center",
        name="Lowest"
    )
elif chart_mode == "comparison":
    comparison_columns = [
        col for col in metric_columns
        if re.fullmatch(r"(?:revenue|aov)_20\d{2}", col.lower())
    ]

    if len(comparison_columns) == 2:
        chart_df = df[
            [group_column] + comparison_columns
        ].melt(
            id_vars=group_column,
            value_vars=comparison_columns,
            var_name="Year",
            value_name="Comparison Value"
        )

        chart_df["Year"] = chart_df["Year"].str.replace(
            "revenue_",
            "",
            regex=False
        ).str.replace(
            "aov_",
            "",
            regex=False
        )

        if all("aov" in col.lower() for col in comparison_columns):
            chart_metric = "Average Order Value"
        else:
            chart_metric = "Completed Revenue"

        fig = px.bar(
            chart_df,
            x=group_column,
            y="Comparison Value",
            color="Year",
            barmode="group",
            title=f"{chart_metric} Comparison by {group_name}",
            labels={
                group_column: group_name,
                "Comparison Value": chart_metric,
                "Year": "Year"
            }
        )

    else:
        fig = px.bar(
            df,
            x=group_column,
            y=value_column,
            title=f"{metric_name} by {group_name}",
            labels={
                group_column: group_name,
                value_column: metric_name
            }
        )
else:
    fig = px.bar(
        df,
        x=group_column,
        y=value_column,
        title=f"{metric_name} by {group_name}",
        labels={
            group_column: group_name,
            value_column: metric_name
        }
    )

output_file = "visualization.html"

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0E1117",
    plot_bgcolor="#0E1117",
    font=dict(color="#FAFAFA"),
    title_font=dict(size=20),
    margin=dict(l=60, r=30, t=70, b=60),
    yaxis=dict(rangemode="tozero")
)

fig.write_html(
    output_file,
    include_plotlyjs="cdn"
)

print(f"Chart saved to: {output_file}")
