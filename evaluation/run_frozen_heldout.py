"""Run the frozen 50-question benchmark through the real query pipeline.

Examples:
    python evaluation/run_frozen_heldout.py --dry-run
    python evaluation/run_frozen_heldout.py --provider ollama
    python evaluation/run_frozen_heldout.py --provider ollama --dataset branch_loan

The dry run validates benchmark/catalog/database wiring and oracle SQL without
calling an LLM. Results are written to evaluation/reports/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
import time
import os
import urllib.error
import urllib.request
from urllib.parse import urlsplit, urlunsplit
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

BENCHMARK_PATH = BASE_DIR / "evaluation" / "frozen_heldout_questions.json"
REPORT_DIR = BASE_DIR / "evaluation" / "reports"
TOLERANCE = 0.01
DATASET_NAMES = {"hr_analytics", "retail_sales", "branch_loan"}
def _preflight_ollama() -> None:
    """Abort benchmark execution if Ollama or the configured model is unavailable."""
    generate_url = os.getenv(
        "OLLAMA_URL",
        "http://127.0.0.1:11434/api/generate",
    )
    parsed = urlsplit(generate_url)
    tags_url = urlunsplit(
        (parsed.scheme, parsed.netloc, "/api/tags", "", "")
    )
    model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

    request = urllib.request.Request(tags_url, method="GET")

    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Ollama preflight failed at {tags_url}. "
            "Start Ollama and verify the server is reachable."
        ) from exc

    available_models = {
        item.get("name")
        for item in payload.get("models", [])
        if isinstance(item, dict)
    }

    if model not in available_models:
        raise RuntimeError(
            f"Ollama is reachable, but model '{model}' is not installed. "
            f"Available models: {sorted(available_models)}"
        )

    print(f"Ollama preflight passed: {model}")

def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _resolve_local_database(stored_path: str | Path) -> Path:
    """Resolve a database path from this checkout, not a stale machine path."""
    stored = str(stored_path)
    raw = Path(stored)
    basename = PureWindowsPath(stored).name
    candidates = [
        raw if raw.is_absolute() else BASE_DIR / raw,
        BASE_DIR / "data" / "uploaded_datasets" / basename,
        BASE_DIR / "data" / "benchmarks" / "hr_analytics" / basename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not resolve database file: {stored_path}")


def _registered_catalogs() -> dict[str, dict]:
    registry_path = BASE_DIR / "data" / "uploaded_datasets" / "registry.json"
    if not registry_path.exists():
        return {}
    registry = _load_json(registry_path)
    found = {}
    for record in registry.get("datasets", []):
        catalog = record.get("catalog")
        if not isinstance(catalog, dict):
            continue
        name = str(catalog.get("dataset_id") or record.get("name") or "").lower()
        if "retail" in name or "retail" in str(record.get("name", "")).lower():
            db_path = _resolve_local_database(
                record.get("database_path") or catalog.get("database", {}).get("file", "")
            )
            catalog = json.loads(json.dumps(catalog))
            catalog["database"]["file"] = str(db_path)
            found["retail_sales"] = catalog
        elif "hr" in name or "hr" in str(record.get("name", "")).lower():
            db_path = _resolve_local_database(
                record.get("database_path") or catalog.get("database", {}).get("file", "")
            )
            catalog = json.loads(json.dumps(catalog))
            catalog["database"]["file"] = str(db_path)
            found["hr_analytics"] = catalog
    return found


def _branch_loan_database() -> Path:
    """Find a DB with exactly the benchmark's Branch & Loan table pair."""
    matches = []
    for path in sorted((BASE_DIR / "data" / "uploaded_datasets").glob("*.db")):
        try:
            with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as conn:
                tables = {
                    row[0] for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
                if {"branches", "loans"}.issubset(tables):
                    branch_count = conn.execute("SELECT COUNT(*) FROM branches").fetchone()[0]
                    loan_count = conn.execute("SELECT COUNT(*) FROM loans").fetchone()[0]
                    if branch_count == 4 and loan_count == 7:
                        matches.append(path.resolve())
        except sqlite3.Error:
            continue
    if not matches:
        raise FileNotFoundError("No Branch & Loan database matching 4 branches and 7 loans was found.")
    # Duplicate copies are expected in this snapshot; choose deterministically.
    hashes = {hashlib.sha256(path.read_bytes()).hexdigest() for path in matches}
    if len(hashes) != 1:
        raise RuntimeError(
            "Multiple non-identical Branch & Loan databases match the schema; "
            "refusing to choose one automatically."
        )
    return matches[0]


def _build_branch_loan_catalog(database_path: Path) -> dict:
    """Use the same profiler/adapter path as uploaded datasets, with known PKs."""
    import pandas as pd
    from ingestion.catalog_generator import generate_dataset_catalog
    from ingestion.catalog_adapter import build_query_catalog

    with sqlite3.connect(f"{database_path.as_uri()}?mode=ro", uri=True) as conn:
        frames = {
            table: pd.read_sql_query(f'SELECT * FROM "{table}"', conn)
            for table in ("branches", "loans")
        }
    generated = generate_dataset_catalog(frames)
    return build_query_catalog(
        generated,
        dataset_name="Branch & Loan Benchmark",
        confirmed_primary_keys={
            "branches": "branch_code",
            "loans": "loan_ref",
        },
        database_file=str(database_path),
    )


def _build_csv_dataset_catalog(
    dataset_name: str,
    csv_directory: Path,
    database_path: Path,
    primary_keys: dict[str, str],
) -> dict:
    """Build an isolated benchmark catalog using the production upload path."""
    import pandas as pd
    from ingestion.catalog_generator import generate_dataset_catalog
    from ingestion.catalog_adapter import build_query_catalog

    frames = {
        path.stem: pd.read_csv(path)
        for path in sorted(csv_directory.glob("*.csv"))
    }
    if not frames:
        raise FileNotFoundError(f"No CSV files found in {csv_directory}")

    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as conn:
        for table_name, frame in frames.items():
            frame.to_sql(table_name, conn, if_exists="replace", index=False)

    generated = generate_dataset_catalog(frames)
    return build_query_catalog(
        generated,
        dataset_name=dataset_name,
        confirmed_primary_keys=primary_keys,
        database_file=str(database_path.resolve()),
    )


def load_dataset_catalogs() -> dict[str, dict]:
    from catalog.catalog_loader import load_catalog, validate_catalog

    catalogs = _registered_catalogs()

    # HR uses the frozen benchmark database and its maintained catalog.
    hr_path = BASE_DIR / "catalog" / "hr_analytics.json"
    if hr_path.exists():
        hr_catalog = load_catalog(hr_path)
        hr_catalog["database"]["file"] = str(
            _resolve_local_database(hr_catalog["database"]["file"])
        )
        catalogs["hr_analytics"] = hr_catalog

    # The frozen Retail benchmark intentionally uses a separate small
    # generalization dataset (sales/stores/products), not the older uploaded
    # Retail Sales registry database (orders/customers/products).
    retail_csv_dir = BASE_DIR / "data" / "generalization_test" / "retail_sales"
    retail_db = REPORT_DIR / ".benchmark_databases" / "retail_sales.db"
    catalogs["retail_sales"] = _build_csv_dataset_catalog(
        "Retail Sales Benchmark",
        retail_csv_dir,
        retail_db,
        {
            "sales": "sale_id",
            "stores": "store_id",
            "products": "product_id",
        },
    )

    # Branch & Loan has no persisted registry catalog in this snapshot.
    branch_db = _branch_loan_database()
    catalogs["branch_loan"] = _build_branch_loan_catalog(branch_db)

    missing = DATASET_NAMES - set(catalogs)
    if missing:
        raise RuntimeError(f"Missing catalogs for datasets: {sorted(missing)}")

    for name, catalog in catalogs.items():
        validate_catalog(catalog)
        db_path = Path(catalog["database"]["file"])
        if not db_path.is_file():
            raise FileNotFoundError(f"{name} database does not exist: {db_path}")
    return catalogs


def _value_matches(actual: Any, expected: Any) -> bool:
    if isinstance(actual, (int, float)) and not isinstance(actual, bool):
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            return math.isclose(
                float(actual), float(expected), rel_tol=1e-4, abs_tol=TOLERANCE
            )
    return actual == expected


def _row_matches(actual: list, expected: list) -> bool:
    return len(actual) == len(expected) and all(
        _value_matches(a, e) for a, e in zip(actual, expected)
    )


def rows_match(actual_rows: list[list], expected_rows: list[list], ordered: bool) -> bool:
    if len(actual_rows) != len(expected_rows):
        return False
    if any(len(a) != len(e) for a, e in zip(actual_rows, expected_rows)):
        return False
    if ordered:
        return all(_row_matches(a, e) for a, e in zip(actual_rows, expected_rows))

    # Multiset matching; supports duplicate rows and numeric tolerance.
    expected_to_actual = [-1] * len(expected_rows)

    def assign(actual_index: int, seen_expected: set[int]) -> bool:
        for expected_index, expected in enumerate(expected_rows):
            if expected_index in seen_expected:
                continue
            if not _row_matches(actual_rows[actual_index], expected):
                continue
            seen_expected.add(expected_index)
            if (
                expected_to_actual[expected_index] == -1
                or assign(expected_to_actual[expected_index], seen_expected)
            ):
                expected_to_actual[expected_index] = actual_index
                return True
        return False

    return all(assign(index, set()) for index in range(len(actual_rows)))


def _is_clarification(result) -> bool:
    if getattr(result, "clarification_requests", None):
        return True
    answer = str(getattr(result, "answer", "") or "").strip()
    has_question = "?" in answer
    has_confident_result = bool(getattr(result, "sql", None)) or bool(
        getattr(result, "rows", None)
    )
    return has_question and not has_confident_result


def _is_decline(result) -> bool:
    answer = str(getattr(result, "answer", "") or "").lower()
    refusal_phrases = (
        "cannot", "can't", "unable to", "not available", "does not contain",
        "don't have", "do not have", "not supported", "cannot be calculated",
        "can't be calculated", "cannot be reliably", "insufficient data",
        "not enough data", "doesn't support",
    )
    has_refusal = any(phrase in answer for phrase in refusal_phrases)
    has_confident_result = bool(getattr(result, "sql", None)) or bool(
        getattr(result, "rows", None)
    )
    return has_refusal and not has_confident_result


def _error_subtype(exc: Exception | None, result=None) -> str | None:
    if exc is not None:
        message = str(exc).lower()
        if isinstance(exc, TimeoutError) or "timed out" in message:
            return "timeout"
        if "could not connect" in message or "connection" in message:
            return "connection"
        if "http " in message:
            return "http_status"
        if "invalid json" in message or "unexpected response" in message:
            return "invalid_json"
        if "safely build a query" in message:
            return "plan_rejected"
        return type(exc).__name__.lower()
    if result is not None and not getattr(result, "sql", None):
        if getattr(result, "sql_method", None) is None:
            return "no_plan_or_route"
    return None


def _evaluate_question(item: dict, result, exc: Exception | None = None) -> tuple[str, str]:
    behavior = item["expected_behavior"]
    if exc is not None:
        return "FAIL", f"Execution error: {type(exc).__name__}: {exc}"

    if behavior == "answer":
        if getattr(result, "route", None) != "SQL":
            return "FAIL", f"Expected SQL route; got {getattr(result, 'route', None)!r}"
        if getattr(result, "sql", None) is None or getattr(result, "rows", None) is None:
            return "FAIL", "No executable SQL result returned."
        if rows_match(result.rows, item["expected_result"], ordered=False):
            return "PASS", "Oracle result matched."
        return "FAIL", f"Result mismatch: actual={result.rows!r}, expected={item['expected_result']!r}"

    if behavior == "clarify":
        if _is_clarification(result):
            return "PASS", "Assistant requested clarification without returning a confident result."
        return "FAIL", "Expected a clarification question; assistant did not clarify."

    if behavior == "decline":
        if _is_decline(result):
            return "PASS", "Assistant declined unsupported analysis without returning a result."
        return "FAIL", "Expected an explicit decline; assistant did not safely decline."

    return "ERROR", f"Unknown expected_behavior: {behavior!r}"

def _evaluation_failure_stage(
    item: dict,
    result,
    exc: Exception | None,
    status: str,
) -> str | None:
    """Classify why the benchmark evaluation failed."""
    if status in ("PASS", "DRY_RUN"):
        return None

    if exc is not None:
        if isinstance(exc, AssertionError):
            return "oracle_validation"
        return "execution_error"

    behavior = item["expected_behavior"]

    if behavior == "answer":
        if getattr(result, "route", None) != "SQL":
            return "routing"
        pipeline_stage = getattr(result, "failure_stage", None)
        if pipeline_stage:
            return pipeline_stage

        if getattr(result, "sql", None) is None:
            return "plan_generation"
        if getattr(result, "rows", None) is None:
            return "sql_execution"
        return "result_mismatch"

    if behavior == "clarify":
        return "clarification"

    if behavior == "decline":
        return "decline"

    return "benchmark_definition"

def _oracle_check(item: dict, database_path: Path) -> bool:
    if item["expected_behavior"] != "answer":
        return True
    with sqlite3.connect(f"{database_path.as_uri()}?mode=ro", uri=True) as conn:
        actual = [list(row) for row in conn.execute(item["oracle_sql"]).fetchall()]
    return rows_match(actual, item["expected_result"], ordered=False)


def run(provider: str, selected_dataset: str | None = None, dry_run: bool = False) -> dict:
    if provider == "ollama" and not dry_run:
        _preflight_ollama()

    from query_pipeline import analyze_question
    from llm_provider import (
        set_benchmark_context,
        reset_benchmark_context,
    )
    benchmark = _load_json(BENCHMARK_PATH)
    if benchmark.get("total_questions") != 50:
        raise ValueError(f"Expected frozen benchmark total_questions=50; got {benchmark.get('total_questions')!r}")

    catalogs = load_dataset_catalogs()
    dataset_names = [selected_dataset] if selected_dataset else list(benchmark["datasets"])
    unknown = set(dataset_names) - set(benchmark["datasets"])
    if unknown:
        raise ValueError(f"Unknown benchmark dataset(s): {sorted(unknown)}")

    report = {
        "benchmark_file": str(BENCHMARK_PATH.relative_to(BASE_DIR)),
        "benchmark_frozen": benchmark.get("frozen"),
        "provider": provider,
        "model": None,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "datasets": {},
        "results": [],
    }

    if not dry_run:
        import os
        report["model"] = {
            "ollama": os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
            "claude": os.getenv("CLAUDE_MODEL", "claude-haiku-4-5-20251001"),
            "gemini": os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        }.get(provider)

    for dataset_name in dataset_names:
        dataset = benchmark["datasets"][dataset_name]
        catalog = catalogs[dataset_name]
        db_path = Path(catalog["database"]["file"])
        counts = defaultdict(int)

        for item in dataset["questions"]:
            question_id = item["id"]
            started = time.perf_counter()
            result = None
            exc = None
            status = "DRY_RUN"
            details = "Catalog and oracle wiring validated; model not called."

            try:
                oracle_ok = _oracle_check(item, db_path)
                if not oracle_ok:
                    raise AssertionError(
                        f"Oracle SQL does not match frozen expected_result for {question_id}."
                    )
                if not dry_run:
                    context_token = set_benchmark_context(
                        benchmark_id=question_id,
                        dataset=dataset_name,
                    )

                    try:
                        result = analyze_question(
                            item["question"],
                            provider=provider,
                            catalog=catalog,
                        )
                        status, details = _evaluate_question(item, result)
                    finally:
                        reset_benchmark_context(context_token)
            except Exception as error:
                exc = error
                status, details = _evaluate_question(item, result, exc)

            latency_ms = round((time.perf_counter() - started) * 1000, 3)
            counts["total"] += 1
            counts[item["expected_behavior"] + "_total"] += 1
            if status == "PASS":
                counts["passed"] += 1
                counts[item["expected_behavior"] + "_passed"] += 1
            elif status == "FAIL":
                counts["failed"] += 1
            elif status == "ERROR":
                counts["errors"] += 1
            elif status == "DRY_RUN":
                counts["dry_run"] += 1

            record = {
                "benchmark_id": question_id,
                "dataset": dataset_name,
                "question": item["question"],
                "expected_behavior": item["expected_behavior"],
                "status": status,
                "details": details,
                "pipeline_failure_stage": getattr(result, "failure_stage", None),
                "evaluation_failure_stage": _evaluation_failure_stage(
                    item=item,
                    result=result,
                    exc=exc,
                    status=status,
                ),
                "route": getattr(result, "route", None),
                "sql_method": getattr(result, "sql_method", None),
                "plan": getattr(result, "plan", None),
                "sql": getattr(result, "sql", None),
                "answer": getattr(result, "answer", None),
                "rows": getattr(result, "rows", None),
                "clarification_requests": getattr(result, "clarification_requests", None),
                "latency_ms": latency_ms,
                "error_type": type(exc).__name__ if exc else None,
                "error_subtype": _error_subtype(exc, result),
            }
            report["results"].append(record)
            print(f"{status:8} {question_id} | {latency_ms:9.1f} ms | {details}")

        total = counts["total"]
        report["datasets"][dataset_name] = {
            **dict(counts),
            "accuracy_percent": round(100 * counts["passed"] / total, 2) if total else 0.0,
            "answerable_accuracy_percent": (
                round(100 * counts["answer_passed"] / counts["answer_total"], 2)
                if counts["answer_total"] else None
            ),
        }

    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report["summary"] = {
        "total": len(report["results"]),
        "passed": sum(x["status"] == "PASS" for x in report["results"]),
        "failed": sum(x["status"] == "FAIL" for x in report["results"]),
        "errors": sum(x["status"] == "ERROR" for x in report["results"]),
        "dry_run": dry_run,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "_dry_run" if dry_run else ""
    report_path = REPORT_DIR / f"frozen_heldout_{provider}{suffix}_{stamp}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(report_path)
    print("\n========== FROZEN HELD-OUT SUMMARY ==========")
    print(json.dumps(report["datasets"], indent=2))
    print(f"Report: {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", default="ollama", choices=("ollama", "claude", "gemini"))
    parser.add_argument("--dataset", choices=tuple(sorted(DATASET_NAMES)))
    parser.add_argument("--dry-run", action="store_true", help="Validate catalog/database/oracle wiring without LLM calls.")
    args = parser.parse_args()
    run(provider=args.provider, selected_dataset=args.dataset, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
