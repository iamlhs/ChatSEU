#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python}"
SMOKE_ROOT="${SMOKE_ROOT:-artifacts/smoke}"
export PYTHONPATH="${PYTHONPATH:-}:src"

prepare() {
  "$PYTHON_BIN" scripts/build_data.py --size 8 --eval-size 5 --seed 42 --force --output data/processed/dev_fixture
}
sft() {
  "$PYTHON_BIN" scripts/train_sft.py --config configs/sft.yaml --max-steps 2 --dataset-limit 8 --output "$SMOKE_ROOT/sft"
}
preferences() {
  "$PYTHON_BIN" scripts/build_rule_preferences.py --output "$SMOKE_ROOT/preferences/rule_dpo.jsonl"
  "$PYTHON_BIN" scripts/generate_candidates.py --cases data/processed/dev_fixture/eval.jsonl --adapter "$SMOKE_ROOT/sft" --limit 1 --max-new-tokens 64 --output "$SMOKE_ROOT/preferences/candidates.jsonl"
}
dpo() {
  "$PYTHON_BIN" scripts/train_dpo.py --config configs/dpo.yaml --sft-adapter "$SMOKE_ROOT/sft" --dataset "$SMOKE_ROOT/preferences/rule_dpo.jsonl" --output "$SMOKE_ROOT/dpo" --max-steps 2 --dataset-limit 4
}
grpo() {
  "$PYTHON_BIN" scripts/train_grpo.py --config configs/grpo.yaml --source-adapter "$SMOKE_ROOT/dpo" --dataset "$SMOKE_ROOT/preferences/rule_dpo.jsonl" --output "$SMOKE_ROOT/grpo" --max-steps 2 --dataset-limit 4
}
evaluate() {
  "$PYTHON_BIN" scripts/evaluate.py --gateway fake --cases data/processed/dev_fixture/eval.jsonl --output "$SMOKE_ROOT/eval/fake"
}

stage="${1:-help}"
case "$stage" in
  prepare|sft|preferences|dpo|grpo|evaluate) "$stage" ;;
  smoke) prepare; sft; preferences; dpo; grpo; evaluate ;;
  *)
    printf 'Usage: %s {prepare|sft|preferences|dpo|grpo|evaluate|smoke}\n' "$0" >&2
    exit 2
    ;;
esac
