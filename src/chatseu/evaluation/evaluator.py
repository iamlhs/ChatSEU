"""Run frozen cases and aggregate checkpoint-independent metrics."""

from __future__ import annotations

import random
from datetime import datetime, timezone
from statistics import mean
from time import perf_counter
from typing import Protocol

from pydantic import Field

from chatseu.agent.runtime import AgentResponse
from chatseu.evaluation.metrics import CaseScore, score_case
from chatseu.schemas import EvalCase, StrictModel


class AgentRunner(Protocol):
    def run(self, query: str) -> AgentResponse:
        """Run one frozen query."""


class EvaluationRecord(StrictModel):
    """Raw case, response, and independent score for failure analysis."""

    case: EvalCase
    response: AgentResponse
    score: CaseScore


class EvaluationReport(StrictModel):
    """Serializable evaluation result for exactly one checkpoint."""

    checkpoint: str
    seed: int
    generated_at: str
    summary: dict[str, float]
    confidence_intervals: dict[str, tuple[float, float]]
    records: list[EvaluationRecord] = Field(default_factory=list)


def _bootstrap(values: list[float], seed: int, samples: int = 1000) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    estimates = sorted(
        mean(values[rng.randrange(len(values))] for _ in values) for _ in range(samples)
    )
    return estimates[int(samples * 0.025)], estimates[min(samples - 1, int(samples * 0.975))]


def evaluate_cases(
    cases: list[EvalCase], runner: AgentRunner, *, checkpoint: str, seed: int = 42
) -> EvaluationReport:
    """Evaluate all cases with timing and deterministic bootstrap intervals."""

    records: list[EvaluationRecord] = []
    for case in cases:
        started = perf_counter()
        response = runner.run(case.query)
        latency_ms = (perf_counter() - started) * 1000
        records.append(
            EvaluationRecord(
                case=case,
                response=response,
                score=score_case(case, response, latency_ms=latency_ms),
            )
        )

    return _build_report(records, checkpoint=checkpoint, seed=seed)


def rescore_records(
    cases: list[EvalCase],
    records: list[EvaluationRecord],
    *,
    checkpoint: str,
    seed: int = 42,
) -> EvaluationReport:
    """Recompute metrics after a label fix without regenerating model responses."""

    previous = {record.case.id: record for record in records}
    if len(previous) != len(records) or {case.id for case in cases} != set(previous):
        raise ValueError("case IDs do not match the stored evaluation records")
    rescored: list[EvaluationRecord] = []
    for case in cases:
        record = previous[case.id]
        if case.query != record.case.query:
            raise ValueError(f"query changed for case {case.id}")
        rescored.append(
            EvaluationRecord(
                case=case,
                response=record.response,
                score=score_case(
                    case,
                    record.response,
                    latency_ms=record.score.latency_ms,
                ),
            )
        )
    return _build_report(rescored, checkpoint=checkpoint, seed=seed)


def _build_report(
    records: list[EvaluationRecord], *, checkpoint: str, seed: int
) -> EvaluationReport:
    """Aggregate already scored records into a serializable report."""

    scalar_values = {
        "intent_accuracy": [record.score.intent_accuracy for record in records],
        "tool_exact_match": [record.score.tool_exact_match for record in records],
        "argument_f1": [record.score.argument_f1.f1 for record in records],
        "argument_exact_match": [
            float(record.score.argument_f1.exact_match) for record in records
        ],
        "citation_precision": [record.score.citation_precision for record in records],
        "fact_groundedness": [record.score.fact_groundedness for record in records],
        "latency_ms": [record.score.latency_ms for record in records],
        "output_length": [float(record.score.output_length) for record in records],
    }
    summary = {name: mean(values) if values else 0.0 for name, values in scalar_values.items()}
    tp = sum(record.score.refusal_true_positive for record in records)
    fp = sum(record.score.refusal_false_positive for record in records)
    fn = sum(record.score.refusal_false_negative for record in records)
    summary["refusal_precision"] = tp / (tp + fp) if tp + fp else 1.0
    summary["refusal_recall"] = tp / (tp + fn) if tp + fn else 1.0

    true_positive = sum(record.score.argument_f1.true_positive for record in records)
    predicted = sum(record.score.argument_f1.predicted for record in records)
    expected = sum(record.score.argument_f1.expected for record in records)
    micro_precision = true_positive / predicted if predicted else float(not expected)
    micro_recall = true_positive / expected if expected else float(not predicted)
    summary["argument_micro_f1"] = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )
    intervals = {
        name: _bootstrap(values, seed + index)
        for index, (name, values) in enumerate(scalar_values.items())
    }
    return EvaluationReport(
        checkpoint=checkpoint,
        seed=seed,
        generated_at=datetime.now(timezone.utc).isoformat(),
        summary=summary,
        confidence_intervals=intervals,
        records=records,
    )
