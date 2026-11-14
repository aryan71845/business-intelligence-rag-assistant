
import subprocess
import re

question = input("Ask your question: ").strip()
question_lower = question.lower()

if not question:
    print("Please enter a question.")
    raise SystemExit(0)


# ---------------- KEYWORDS ----------------

metric_keywords = [
    "revenue", "sales", "earnings", "income", "money",
    "orders", "customers", "average order value", "aov",
    "cancellation rate", "refund rate",
    "cancellation percentage", "refund percentage",
    "refund percent", "completed orders",
    "completed revenue", "cancelled orders",
    "refunded orders", "performance",
    "city", "product", "category"
]

definition_phrases = [
    "definition",
    "define ",
    "meaning of",
    "what does",
    "explain",
    "how is it calculated",
    "how is aov calculated",
    "how is average order value calculated"
]

value_intent_phrases = [
    "what was",
    "how much",
    "current value",
    "show me",
    "calculate",
    "compare",
    "trend",
    "by month",
    "monthly",
    "by city",
    "by category",
    "in 2024",
    "in 2025",
    "in 2026"
]

# ---------------- ROUTING ----------------

has_metric = any(
    keyword in question_lower
    for keyword in metric_keywords
)

explicit_definition = any(
    phrase in question_lower
    for phrase in definition_phrases
)

has_value_intent = any(
    phrase in question_lower
    for phrase in value_intent_phrases
)

asks_what_is = (
    question_lower.startswith("what is")
    or question_lower.startswith("what's")
)

if "performance" in question_lower:
    route = "SQL + RAG"

elif explicit_definition and not has_value_intent:
    route = "RAG"

elif has_metric and asks_what_is:
    route = "SQL + RAG"

elif has_metric:
    route = "SQL"

else:
    route = "FALLBACK"


print("Route:", route, flush=True)


# ---------------- VISUALIZATION ----------------

chart_keywords = [
    "chart", "graph", "plot", "visualize",
    "line chart", "bar chart", "pie chart",
    "monthly", "by month", "each month",
    "by city", "by category", "by product"
]


# ---------------- EXECUTE ROUTE ----------------

if route == "SQL":

    subprocess.run(
        ["python", "sql/text_to_sql.py"],
        input=question,
        text=True,
        check=True
    )

    if any(word in question_lower for word in chart_keywords):
        subprocess.run(
            ["python", "visualize.py", question],
            check=True
        )


elif route == "RAG":

    print("RAG_ROUTE_ONLY")


elif route == "SQL + RAG":

    subprocess.run(
        ["python", "combined.py"],
        input=question,
        text=True,
        check=True
    )


else:

    print("\nFinal Business Answer:")
    print(
        "I can answer questions related to business data, "
        "metrics, definitions, and visualizations available "
        "in this project."
    )
