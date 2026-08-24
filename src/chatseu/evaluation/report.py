"""Write JSONL evidence and a self-contained evaluation report."""

from __future__ import annotations

import html
import json
from pathlib import Path

from chatseu.evaluation.evaluator import EvaluationReport


def write_report_files(report: EvaluationReport, output: Path) -> None:
    """Persist summary, raw records, and an HTML failure view."""

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary_payload = report.model_dump(mode="json", exclude={"records"})
    (output / "summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (output / "records.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for record in report.records:
            handle.write(
                json.dumps(record.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
                + "\n"
            )
    render_report(report, output / "report.html")


def render_report(report: EvaluationReport, path: Path) -> None:
    """Render compact metrics and failures grouped by template family."""

    metric_rows = "".join(
        f"<tr><th>{html.escape(name)}</th><td>{value:.4f}</td></tr>"
        for name, value in sorted(report.summary.items())
    )
    failures: dict[str, list] = {}
    for record in report.records:
        if record.score.intent_accuracy < 1 or record.score.tool_exact_match < 1:
            failures.setdefault(record.case.template_family, []).append(record)
    sections: list[str] = []
    for family, records in sorted(failures.items()):
        rows = "".join(
            "<tr>"
            f"<td>{html.escape(record.case.id)}</td>"
            f"<td>{html.escape(record.case.query)}</td>"
            f"<td>{html.escape(record.response.answer)}</td>"
            "</tr>"
            for record in records
        )
        sections.append(
            f"<h2>{html.escape(family)}</h2><table><tr><th>ID</th><th>Query</th>"
            f"<th>Raw answer</th></tr>{rows}</table>"
        )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>ChatSEU evaluation</title>
<style>body{{font:14px system-ui;margin:32px;max-width:1100px}}table{{border-collapse:collapse;width:100%;margin:12px 0 28px}}th,td{{border:1px solid #bbb;padding:8px;text-align:left;vertical-align:top}}th{{background:#eee}}code{{white-space:pre-wrap}}</style>
</head><body><h1>{html.escape(report.checkpoint)}</h1><table>{metric_rows}</table>
<h1>Failures by template family</h1>{''.join(sections) or '<p>No routing/tool failures.</p>'}</body></html>
"""
    Path(path).write_text(document, encoding="utf-8")
