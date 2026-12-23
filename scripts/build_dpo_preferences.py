"""CLI for deterministic, rule-labelled DPO preference construction."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from chatseu.data.build_dpo_preferences import build_rule_preferences
from chatseu.data.io import read_jsonl
from chatseu.schemas import SFTExample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--hard-negatives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-support-route", type=int, default=12)
    args = parser.parse_args()

    rows = build_rule_preferences(
        read_jsonl(args.base, SFTExample),
        read_jsonl(args.hard_negatives, SFTExample),
        per_support_route=args.per_support_route,
    )
    payload = "".join(
        json.dumps(row.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
        + "\n"
        for row in rows
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8", newline="\n")
    counts: dict[str, int] = {}
    for row in rows:
        route = row.template_family.split("_dpo_")[-1]
        counts[route] = counts.get(route, 0) + 1
    print(
        json.dumps(
            {
                "rows": len(rows),
                "route_counts": counts,
                "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
