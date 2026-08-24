"""Generate two auditable SFT-adapter candidates per frozen prompt."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from chatseu.data.io import read_jsonl
from chatseu.data.preferences import Candidate, CandidatePair
from chatseu.schemas import EvalCase


def _generate(
    model,
    tokenizer,
    prompt: str,
    *,
    seed: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> str:
    from transformers import set_seed

    set_seed(seed)
    messages = [
        {
            "role": "system",
            "content": "你是校园问答助手。只给出可观察的答案或 JSON 工具调用。",
        },
        {"role": "user", "content": prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    output = model.generate(
        **inputs,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
    )
    generated = output[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def generate_pairs(
    cases: list[EvalCase],
    *,
    model_name: str,
    adapter_path: Path,
    limit: int | None,
    max_new_tokens: int,
) -> list[CandidatePair]:
    """Load one adapter and create distinct candidate pairs."""

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    pairs: list[CandidatePair] = []
    selected = cases if limit is None else cases[:limit]
    for index, case in enumerate(selected):
        first_seed = 11000 + index
        first_text = _generate(
            model,
            tokenizer,
            case.query,
            seed=first_seed,
            temperature=0.7,
            top_p=0.9,
            max_new_tokens=max_new_tokens,
        )
        second_text = ""
        second_seed = 29000 + index
        for retry in range(3):
            candidate_seed = second_seed + retry * 1009
            second_text = _generate(
                model,
                tokenizer,
                case.query,
                seed=candidate_seed,
                temperature=0.9,
                top_p=0.95,
                max_new_tokens=max_new_tokens,
            )
            if second_text and second_text != first_text:
                second_seed = candidate_seed
                break
        if not first_text or not second_text or first_text == second_text:
            raise RuntimeError(f"could not generate distinct candidates for {case.id}")
        pairs.append(
            CandidatePair(
                id=f"pair-{case.id}",
                template_family=case.template_family,
                prompt=case.query,
                candidate_a=Candidate(
                    id=f"{case.id}-a",
                    text=first_text,
                    seed=first_seed,
                    temperature=0.7,
                    top_p=0.9,
                ),
                candidate_b=Candidate(
                    id=f"{case.id}-b",
                    text=second_text,
                    seed=second_seed,
                    temperature=0.9,
                    top_p=0.95,
                ),
            )
        )
    return pairs


def write_pairs(path: Path, pairs: list[CandidatePair]) -> None:
    """Atomically write generated pairs after every generation succeeds."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(
            "".join(
                json.dumps(pair.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
                + "\n"
                for pair in pairs
            ),
            encoding="utf-8",
            newline="\n",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    cases = read_jsonl(args.cases, EvalCase)
    pairs = generate_pairs(
        cases,
        model_name=args.model,
        adapter_path=args.adapter,
        limit=args.limit,
        max_new_tokens=args.max_new_tokens,
    )
    write_pairs(args.output, pairs)
    print(f"wrote {len(pairs)} candidate pairs to {args.output}")


if __name__ == "__main__":
    main()
