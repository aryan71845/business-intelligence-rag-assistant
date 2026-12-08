"""Replay saved query plans through the production BI query pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from catalog.catalog_loader import load_catalog
from evaluation.run_frozen_heldout import rows_match
from sql.query_plan import (
    sanitize_query_plan_filters,
    validate_query_plan,
)
from sql.plan_compiler import compile_query_plan
from sql.text_to_sql import execute

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def load_benchmark_lookup(path: str | Path) -> dict[str, dict]:
    """Load frozen benchmark questions indexed by their unique IDs."""
    with open(_resolve_path(path), encoding="utf-8") as handle:
        benchmark = json.load(handle)

    lookup = {}

    for dataset in benchmark["datasets"].values():
        for question in dataset["questions"]:
            question_id = question["id"]

            if question_id in lookup:
                raise ValueError(
                    f"Duplicate benchmark question ID: {question_id}"
                )

            lookup[question_id] = question

    return lookup


def replay_case(
    case: dict[str, Any],
    benchmark_lookup: dict[str, dict] | None = None,
) -> dict[str, Any]:
    required = {
        "case_id",
        "question",
        "raw_plan",
        "catalog_path",
        "database_path",
    }

    missing = sorted(required - case.keys())
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    result = {
        "case_id": case["case_id"],
        "dataset_id": case.get("dataset_id"),
        "benchmark_id": case.get("benchmark_id"),
        "question": case["question"],
        "status": "failed",
        "stage": "load_catalog",
    }

    benchmark_item = None

    if benchmark_lookup is not None:
        result["stage"] = "benchmark_lookup"

        benchmark_id = case.get("benchmark_id")
        benchmark_item = benchmark_lookup.get(benchmark_id)

        if benchmark_item is None:
            result["error_type"] = "BenchmarkMatchError"
            result["error"] = (
                f"No frozen benchmark question found for "
                f"{benchmark_id!r}."
            )
            return result

        expected_behavior = benchmark_item.get("expected_behavior")
        result["expected_behavior"] = expected_behavior

        if expected_behavior != "answer":
            result.update({
                "status": "not_evaluable",
                "stage": "benchmark_behavior",
                "evaluation_note": (
                    "Historical raw plans do not contain the assistant's "
                    "final clarification or decline response."
                ),
            })
            return result

        if "expected_result" not in benchmark_item:
            result["error_type"] = "BenchmarkDefinitionError"
            result["error"] = (
                f"Missing expected_result for {case.get('benchmark_id')!r}."
            )
            return result

    try:
        catalog = load_catalog(_resolve_path(case["catalog_path"]))

        raw_plan = case["raw_plan"]
        if isinstance(raw_plan, str):
            raw_plan = json.loads(raw_plan)

        if not isinstance(raw_plan, dict):
            raise ValueError("raw_plan must be a JSON object")

        result["stage"] = "sanitize"
        sanitized = sanitize_query_plan_filters(
            case["question"], raw_plan, catalog
        )

        result["stage"] = "validate"
        validated = validate_query_plan(
            case["question"],
            sanitized,
            catalog,
            case.get("selected_date_role"),
        )

        result["stage"] = "compile"
        sql, params = compile_query_plan(validated, catalog)

        result["stage"] = "execute"
        allowed_tables = list(catalog["tables"].keys())

        columns, rows = execute(
            sql,
            params,
            db_path=_resolve_path(case["database_path"]),
            allowed_tables=allowed_tables,
        )

        actual_rows = [list(row) for row in rows]

        result.update({
            "sql": sql,
            "params": list(params),
            "columns": columns,
            "rows": actual_rows,
            "row_count": len(actual_rows),
        })

        if benchmark_item is not None:
            result["stage"] = "oracle_validation"

            oracle_match = rows_match(
                actual_rows,
                benchmark_item["expected_result"],
                ordered=False,
            )

            result["oracle_match"] = oracle_match

            if not oracle_match:
                result.update({
                    "status": "failed",
                    "error_type": "OracleMismatch",
                    "error": (
                        "Executed SQL result does not match the "
                        "frozen expected result."
                    ),
                })
                return result

            result.update({
                "status": "passed",
                "stage": "complete",
                "evaluation_note": "Oracle result matched.",
            })

        else:
            # Preserve the original execution-only behaviour for smoke tests.
            result.update({
                "status": "passed",
                "stage": "complete",
            })

    except Exception as exc:
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)

    return result


def replay_cases(
    cases: list[dict[str, Any]],
    benchmark_lookup: dict[str, dict] | None = None,
) -> list[dict[str, Any]]:
    return [
        replay_case(case, benchmark_lookup)
        for case in cases
    ]


def load_cases(path: str | Path) -> list[dict[str, Any]]:
    with open(_resolve_path(path), encoding="utf-8") as handle:
        payload = json.load(handle)

    cases = payload["cases"] if isinstance(payload, dict) else payload

    if not isinstance(cases, list):
        raise ValueError("Replay file must contain a list of cases")

    return cases


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases")
    parser.add_argument("--output")
    parser.add_argument(
        "--benchmark",
        help="Frozen benchmark JSON used for oracle-result comparison.",
    )
    args = parser.parse_args()

    benchmark_lookup = (
        load_benchmark_lookup(args.benchmark)
        if args.benchmark
        else None
    )

    results = replay_cases(
        load_cases(args.cases),
        benchmark_lookup=benchmark_lookup,
    )

    report = {
        "total": len(results),
        "passed": sum(r["status"] == "passed" for r in results),
        "failed": sum(r["status"] == "failed" for r in results),
        "not_evaluable": sum(
            r["status"] == "not_evaluable" for r in results
        ),
        "results": results,
    }

    rendered = json.dumps(report, indent=2, default=str)

    if args.output:
        output_path = _resolve_path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")

    print(rendered)

    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())