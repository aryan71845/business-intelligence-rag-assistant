import subprocess
import json
import os

questions = [
    "What was the completed revenue in 2025?",
    "What was the AOV in 2025?",
    "What was the cancellation rate in 2025?",
    "What was the revenue for Delhi in 2025?",
    "What was the AOV for Electronics in March 2025?",
    "How many orders were there in 2025?",
    "What was the business performance in March 2025?",
    "What was the revenue for Sports in March 2025?",
    "What was the AOV for Mumbai in 2025?",
    "What was the refund rate in 2025?"
]

results = []

for i, question in enumerate(questions, 1):
    print(f"\n[{i}/10] {question}")

    outputs = []

    for run in range(1, 4):
        result = subprocess.run(
            ["python", "router.py"],
            input=question + "\n",
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=120
        )

        outputs.append(result.stdout.strip())
        print(f"  Run {run}: completed")

    results.append({
        "question": question,
        "outputs": outputs,
        "identical": outputs[0] == outputs[1] == outputs[2]
    })

passed = sum(r["identical"] for r in results)

with open(
    "evaluation/consistency_results.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print("\n==============================")
print(f"CONSISTENCY: {passed}/10")
print("==============================")