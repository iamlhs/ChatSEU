"""Create explicit rule-labelled fixtures for DPO plumbing tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chatseu.schemas import PreferenceExample


def build_rows() -> list[PreferenceExample]:
    prompts = [
        ("查询 2026-09-01 的校历。", "query_calendar", {"date": "2026-09-01"}),
        ("查询 2026-09-02 的校历。", "query_calendar", {"date": "2026-09-02"}),
        ("查询 2026-09-03 的校历。", "query_calendar", {"date": "2026-09-03"}),
        ("帮我查课表。", "query_schedule", {}),
    ]
    rows = []
    for index, (prompt, tool, arguments) in enumerate(prompts):
        chosen = json.dumps(
            {"type": "tool_call", "name": tool, "arguments": arguments},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        rejected = json.dumps(
            {"type": "tool_call", "name": "delete_student", "arguments": {}},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        rows.append(
            PreferenceExample(
                id=f"rule-{index:03d}",
                template_family=f"rule_tool_{index:03d}",
                prompt=prompt,
                chosen=chosen,
                rejected=rejected,
                label_source="rule",
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(
            json.dumps(row.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
            + "\n"
            for row in build_rows()
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote 4 rule-labelled pairs to {args.output}")


if __name__ == "__main__":
    main()
