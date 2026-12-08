
"""Extract historical benchmark plans into offline replay cases."""

from __future__ import annotations

import json
from pathlib import Path
from collections import Counter, defaultdict

from evaluation.run_frozen_heldout import load_dataset_catalogs
from catalog.catalog_loader import validate_catalog

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOG_PATH = PROJECT_ROOT / "logs" / "llm_provider.jsonl"
BENCHMARK_PATH = (
    PROJECT_ROOT / "evaluation" / "frozen_heldout_questions.json"
)

REPLAY_DIR = PROJECT_ROOT / "evaluation" / "replay"
CATALOG_DIR = REPLAY_DIR / "catalogs"

CASES_PATH = REPLAY_DIR / "historical_replay_cases.json"
AUDIT_PATH = REPLAY_DIR / "historical_replay_audit.json"


def parse_raw_output(raw):
    """Parse a JSON plan, including JSON encoded inside a string."""
    parsed = json.loads(raw) if isinstance(raw, str) else raw

    if isinstance(parsed, str):
        parsed = json.loads(parsed)

    if not isinstance(parsed, dict):
        raise ValueError("Raw output is not a JSON object")

    return parsed


def load_jsonl(path: Path) -> list[dict]:
    records = []

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at line {line_number}: {exc}"
                ) from exc

    return records


def load_benchmark_questions() -> dict:
    with BENCHMARK_PATH.open(encoding="utf-8") as handle:
        benchmark = json.load(handle)

    questions = {}

    for dataset, data in benchmark["datasets"].items():
        for question in data["questions"]:
            benchmark_id = question["id"]

            if benchmark_id in questions:
                raise ValueError(
                    f"Duplicate benchmark ID: {benchmark_id}"
                )

            questions[benchmark_id] = {
                "dataset": dataset,
                "question": question,
            }

    return questions


def source_metadata(record: dict) -> dict:
    """Keep the original attempt identity and provider information."""
    fields = (
        "call_id",
        "provider",
        "model",
        "timestamp",
        "latency_ms",
        "status",
        "validation_result",
    )

    return {
        field: record.get(field)
        for field in fields
    }


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str)
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    if not LOG_PATH.is_file():
        raise FileNotFoundError(LOG_PATH)

    if not BENCHMARK_PATH.is_file():
        raise FileNotFoundError(BENCHMARK_PATH)

    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    CATALOG_DIR.mkdir(parents=True, exist_ok=True)

    records = load_jsonl(LOG_PATH)
    questions = load_benchmark_questions()

    # Reuse the exact catalog builders used by the frozen benchmark.
    catalogs = load_dataset_catalogs()

    catalog_paths = {}

    for dataset, catalog in catalogs.items():
        validate_catalog(catalog)

        catalog_path = CATALOG_DIR / f"{dataset}.json"

        write_json(catalog_path, catalog)

        catalog_paths[dataset] = (
            catalog_path.relative_to(PROJECT_ROOT).as_posix()
        )

    tagged = [
        record
        for record in records
        if record.get("benchmark_id") and record.get("raw_output")
    ]

    cases = []
    malformed = []
    unmatched = []
    dataset_mismatches = []

    attempts_per_question = Counter()
    valid_per_dataset = Counter()

    for record_index, record in enumerate(tagged):
        benchmark_id = record["benchmark_id"]
        dataset = record.get("dataset")

        if benchmark_id not in questions:
            unmatched.append({
                "benchmark_id": benchmark_id,
                "dataset": dataset,
                "source_metadata": source_metadata(record),
            })
            continue

        benchmark_entry = questions[benchmark_id]
        expected_dataset = benchmark_entry["dataset"]

        if dataset != expected_dataset:
            dataset_mismatches.append({
                "benchmark_id": benchmark_id,
                "log_dataset": dataset,
                "benchmark_dataset": expected_dataset,
            })
            continue

        if dataset not in catalogs:
            raise ValueError(
                f"No generated catalog for dataset: {dataset}"
            )

        try:
            raw_plan = parse_raw_output(record["raw_output"])
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            malformed.append({
                "record_index": record_index,
                "benchmark_id": benchmark_id,
                "dataset": dataset,
                "error": f"{type(exc).__name__}: {exc}",
                "raw_output": record["raw_output"],
                "source_metadata": source_metadata(record),
            })
            continue

        attempts_per_question[benchmark_id] += 1
        attempt_number = attempts_per_question[benchmark_id]

        cases.append({
            "case_id": f"{benchmark_id}__attempt_{attempt_number:02d}",
            "case_type": "historical_model_attempt",
            "dataset_id": dataset,
            "benchmark_id": benchmark_id,
            "attempt_number": attempt_number,
            "question": benchmark_entry["question"]["question"],
            "raw_plan": raw_plan,
            "catalog_path": catalog_paths[dataset],
            "database_path": catalogs[dataset]["database"]["file"],
            "source_metadata": source_metadata(record),
        })

        valid_per_dataset[dataset] += 1

    available_ids = set(attempts_per_question)
    missing_ids = sorted(set(questions) - available_ids)

    cases_payload = {
        "description": (
            "Historical benchmark model outputs for offline replay. "
            "Each case preserves its original attempt metadata."
        ),
        "source_log": "logs/llm_provider.jsonl",
        "frozen_benchmark": (
            "evaluation/frozen_heldout_questions.json"
        ),
        "total_cases": len(cases),
        "cases": cases,
    }

    audit_payload = {
        "total_tagged_records": len(tagged),
        "valid_replay_cases": len(cases),
        "malformed_outputs": len(malformed),
        "unmatched_records": len(unmatched),
        "dataset_mismatches": dataset_mismatches,
        "unique_questions_with_valid_plans": len(available_ids),
        "questions_without_valid_historical_plans": missing_ids,
        "valid_cases_per_dataset": dict(valid_per_dataset),
        "malformed_records": malformed,
        "unmatched_records": unmatched,
        "catalog_snapshots": catalog_paths,
    }

    write_json(CASES_PATH, cases_payload)
    write_json(AUDIT_PATH, audit_payload)

    print("HISTORICAL EXTRACTION COMPLETE")
    print("Tagged records:", len(tagged))
    print("Valid replay cases:", len(cases))
    print("Malformed outputs:", len(malformed))
    print("Unmatched records:", len(unmatched))
    print("Dataset mismatches:", len(dataset_mismatches))
    print("Questions with valid plans:", len(available_ids))
    print("Questions without valid plans:", len(missing_ids))

    print("\nVALID CASES PER DATASET:")
    for dataset, count in sorted(valid_per_dataset.items()):
        print(f"{dataset}: {count}")

    print("\nGENERATED FILES:")
    print(CASES_PATH.relative_to(PROJECT_ROOT))
    print(AUDIT_PATH.relative_to(PROJECT_ROOT))
    print(CATALOG_DIR.relative_to(PROJECT_ROOT))

    if dataset_mismatches:
        print("\nWARNING: Dataset mismatches detected.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
