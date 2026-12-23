"""Compare two frozen evaluation runs by route and changed case."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def _read(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {row["case"]["id"]: row for row in rows}


def _route_summary(rows: list[dict]) -> dict[str, dict[str, float | int]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["case"]["expected_route"]].append(row)
    summary = {}
    for route, group in sorted(groups.items()):
        summary[route] = {
            "n": len(group),
            "intent_accuracy": mean(row["score"]["intent_accuracy"] for row in group),
            "tool_exact_match": mean(row["score"]["tool_exact_match"] for row in group),
            "citation_precision": mean(row["score"]["citation_precision"] for row in group),
            "fact_groundedness": mean(row["score"]["fact_groundedness"] for row in group),
            "refusal_false_negatives": sum(
                row["score"]["refusal_false_negative"] for row in group
            ),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    baseline = _read(args.baseline)
    candidate = _read(args.candidate)
    if baseline.keys() != candidate.keys():
        raise ValueError("evaluation runs do not contain the same case IDs")

    fields = (
        "intent_accuracy",
        "tool_exact_match",
        "citation_precision",
        "fact_groundedness",
    )
    changed = []
    for case_id in sorted(candidate):
        before = baseline[case_id]
        after = candidate[case_id]
        deltas = {
            field: after["score"][field] - before["score"][field]
            for field in fields
            if after["score"][field] != before["score"][field]
        }
        if deltas:
            changed.append(
                {
                    "id": case_id,
                    "route": after["case"]["expected_route"],
                    "deltas": deltas,
                    "baseline_answer": before["response"]["answer"],
                    "candidate_answer": after["response"]["answer"],
                }
            )
    result = {
        "route_summary": _route_summary(list(candidate.values())),
        "changed_cases": changed,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
