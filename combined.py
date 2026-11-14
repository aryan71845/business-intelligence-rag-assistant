"""Backward-compatible CLI adapter for hybrid business questions."""

import json
import sys

from query_pipeline import analyze_question


def main() -> None:
    question = sys.stdin.read().strip()
    try:
        result = analyze_question(question)
        print(json.dumps(result.to_dict(), ensure_ascii=False, default=str))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
