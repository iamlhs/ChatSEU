"""Gradio interface for append-only human preference annotation."""

from __future__ import annotations

from pathlib import Path

from chatseu.data.preferences import (
    Annotation,
    CandidatePair,
    DisplayPair,
    randomize_pair,
    record_annotation,
)


def _load_pairs(path: Path) -> list[CandidatePair]:
    if not path.exists():
        return []
    return [
        CandidatePair.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _annotated_pair_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        Annotation.model_validate_json(line).pair_id
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def build_app(
    pairs_path: Path = Path("data/preferences/candidates.jsonl"),
    annotations_path: Path = Path("data/preferences/annotations.jsonl"),
):
    """Build a resumable annotation UI without launching a server."""

    import gradio as gr

    pairs = _load_pairs(Path(pairs_path))
    completed = _annotated_pair_ids(Path(annotations_path))
    remaining = [pair for pair in pairs if pair.id not in completed]

    def display_at(index: int) -> tuple[int, DisplayPair | None, str, str, str, str]:
        if index >= len(remaining):
            return index, None, "", "", "", f"Complete: {len(completed) + index}"
        displayed = randomize_pair(remaining[index], seed=42)
        return (
            index,
            displayed,
            displayed.prompt,
            displayed.left.text,
            displayed.right.text,
            f"{len(completed) + index + 1} / {len(completed) + len(remaining)}",
        )

    def choose(
        selection: str,
        index: int,
        displayed: DisplayPair | dict | None,
        reason_tags: list[str],
    ):
        if displayed is None:
            return display_at(index) + ([],)
        pair = DisplayPair.model_validate(displayed)
        if selection == "both_bad" and not reason_tags:
            raise gr.Error("Select at least one reason tag.")
        annotation = Annotation.from_display(
            pair, selection=selection, reason_tags=reason_tags
        )
        record_annotation(Path(annotations_path), annotation)
        return display_at(index + 1) + ([],)

    initial = display_at(0)
    with gr.Blocks(
        title="ChatSEU Preference Annotation", analytics_enabled=False
    ) as app:
        index_state = gr.State(initial[0])
        pair_state = gr.State(initial[1])
        progress = gr.Markdown(initial[5])
        prompt = gr.Textbox(value=initial[2], label="Prompt", interactive=False)
        with gr.Row():
            left = gr.Textbox(value=initial[3], label="Candidate A", lines=12, interactive=False)
            right = gr.Textbox(value=initial[4], label="Candidate B", lines=12, interactive=False)
        reasons = gr.CheckboxGroup(
            ["hallucination", "wrong_tool", "wrong_arguments", "unsafe", "unclear"],
            label="Reason tags",
        )
        with gr.Row():
            left_button = gr.Button("Choose A", variant="primary")
            right_button = gr.Button("Choose B", variant="primary")
            tie_button = gr.Button("Tie")
            both_bad_button = gr.Button("Both bad")
        outputs = [index_state, pair_state, prompt, left, right, progress, reasons]
        inputs = [index_state, pair_state, reasons]
        left_button.click(lambda *args: choose("left", *args), inputs, outputs)
        right_button.click(lambda *args: choose("right", *args), inputs, outputs)
        tie_button.click(lambda *args: choose("tie", *args), inputs, outputs)
        both_bad_button.click(lambda *args: choose("both_bad", *args), inputs, outputs)
    return app


if __name__ == "__main__":
    build_app().launch(server_name="0.0.0.0", server_port=7860)
