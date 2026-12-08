
from evaluation.replay.replay_runner import (
    load_cases,
    replay_case,
    replay_cases,
)


def test_smoke_replay_runs_on_sample_and_hr_without_provider_calls():
    cases = load_cases("evaluation/replay/replay_cases.smoke.json")

    assert len(cases) == 2

    assert {case["dataset_id"] for case in cases} == {
        "sample_business_dataset",
        "hr_analytics",
    }

    assert all(
        case["case_type"] == "constructed_regression_fixture"
        for case in cases
    )

    results = replay_cases(cases)

    assert [result["status"] for result in results] == [
        "passed",
        "passed",
    ]

    assert all(result["stage"] == "complete" for result in results)
    assert all(
        result["sql"].lstrip().upper().startswith("SELECT")
        for result in results
    )
    assert all(result["row_count"] > 0 for result in results)


def test_replay_reports_failure_stage_for_invalid_plan():
    case = {
        "case_id": "invalid-plan",
        "question": "Show employee count.",
        "raw_plan": {"not": "a query plan"},
        "catalog_path": "catalog/hr_analytics.json",
        "database_path": "data/benchmarks/hr_analytics/hr_analytics.db",
    }

    result = replay_case(case)

    assert result["status"] == "failed"
    assert result["stage"] == "validate"
    assert result["error_type"]
    assert result["error"]
