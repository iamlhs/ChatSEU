"""Read-only Gradio comparison over frozen evaluation artifacts."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_REPORTS = {
    "Base": Path("artifacts/final/base"),
    "SFT": Path("artifacts/final/sft"),
    "DPO": Path("artifacts/final/dpo"),
}


def _read_report(directory: Path) -> tuple[dict, list[dict]]:
    summary_path = directory / "summary.json"
    records_path = directory / "records.jsonl"
    if not summary_path.exists() or not records_path.exists():
        return {}, []
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return summary, records


def build_app(report_dirs: dict[str, Path] | None = None):
    """Build the artifact browser without loading any model weights."""

    import gradio as gr

    reports = {name: Path(path) for name, path in (report_dirs or DEFAULT_REPORTS).items()}

    def show(checkpoint: str, case_index: int):
        summary, records = _read_report(reports[checkpoint])
        if not records:
            return {"checkpoint": checkpoint, "status": "not evaluated"}, "", {}, [], []
        index = max(0, min(int(case_index), len(records) - 1))
        record = records[index]
        response = record["response"]
        identity = {
            "checkpoint": summary.get("checkpoint", checkpoint),
            "seed": summary.get("seed"),
            "generated_at": summary.get("generated_at"),
            "case": f"{index + 1}/{len(records)}",
        }
        return identity, record["case"]["query"], response, response.get("citations", []), response.get("tool_trace", [])

    first = next(iter(reports))
    with gr.Blocks(title="ChatSEU Checkpoint Comparison", analytics_enabled=False) as app:
        with gr.Row():
            checkpoint = gr.Dropdown(list(reports), value=first, label="Checkpoint")
            case_index = gr.Number(value=0, precision=0, label="Case index")
            load = gr.Button("Load", variant="primary")
        identity = gr.JSON(label="Run identity")
        query = gr.Textbox(label="Frozen query", interactive=False)
        response = gr.JSON(label="Raw response")
        with gr.Row():
            citations = gr.JSON(label="Citations")
            tool_trace = gr.JSON(label="Tool trace")
        load.click(show, [checkpoint, case_index], [identity, query, response, citations, tool_trace])
    return app


if __name__ == "__main__":
    build_app().launch(server_name="0.0.0.0", server_port=7861)
