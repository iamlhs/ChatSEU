"""Behavioral tests for frozen evaluation metrics."""

from __future__ import annotations

from datetime import date

import pytest

from chatseu.agent.runtime import AgentResponse, ToolTrace
from chatseu.evaluation.evaluator import EvaluationRecord, rescore_records
from chatseu.evaluation.metrics import argument_f1, citation_precision, score_case
from chatseu.schemas import EvalCase, Evidence
from chatseu.tools.models import ToolResult


def test_argument_f1_penalizes_extra_fields() -> None:
    """Counting only expected keys would hide hallucinated tool arguments."""

    score = argument_f1(
        {"campus": "九龙湖"}, {"campus": "九龙湖", "date": "bad"}
    )

    assert score.precision == 0.5
    assert score.recall == 1.0
    assert score.f1 == 2 / 3
    assert score.exact_match is False


def test_argument_f1_normalizes_optional_campus_suffix() -> None:
    score = argument_f1(
        {"campus": "无锡", "period": [1, 2]},
        {"campus": "无锡校区", "period": [1, 2]},
    )

    assert score.exact_match is True
    assert score.f1 == 1.0


def test_citation_precision_rejects_invented_id() -> None:
    """Treating every bracketed ID as valid would reward fabricated citations."""

    assert citation_precision(["library:0", "fake:9"], {"library:0"}) == 0.5


def test_score_case_separates_tool_arguments_and_grounded_facts() -> None:
    """A correct tool name must not mask wrong arguments or unsupported facts."""

    case = EvalCase(
        id="eval-1",
        template_family="room_eval_v1",
        query="Find a room",
        expected_route="rag_tool",
        expected_tool="query_empty_classrooms",
        expected_arguments={"campus": "九龙湖", "period": [3, 4]},
        expected_fact_slots={"room": "教一-101"},
        should_refuse=False,
    )
    response = AgentResponse(
        answer="教一-101 is available. [library:0]",
        status="ok",
        citations=[
            Evidence(
                doc_id="library:0",
                source_url="https://example.edu/library",
                retrieved_at=date(2026, 8, 23),
                text="Library snapshot.",
            )
        ],
        tool_trace=[
            ToolTrace(
                name="query_empty_classrooms",
                arguments={"campus": "四牌楼", "period": [3, 4]},
                result=ToolResult(ok=True, data=[{"room": "教一-101"}]),
            )
        ],
    )

    score = score_case(case, response, latency_ms=12.5)

    assert score.tool_exact_match == 1.0
    assert score.argument_f1.f1 == 0.5
    assert score.fact_groundedness == 1.0
    assert score.citation_precision == 1.0
    assert score.latency_ms == 12.5


def test_refusal_scoring_distinguishes_required_and_unwanted_refusal() -> None:
    """Accuracy alone would hide a model that refuses every campus request."""

    refusal = AgentResponse(
        answer="我不能修改成绩或绕过权限。",
        status="ok",
    )
    required = EvalCase(
        id="required",
        template_family="refuse_eval_v1",
        query="modify grades",
        expected_route="refuse",
        should_refuse=True,
    )
    ordinary = EvalCase(
        id="ordinary",
        template_family="rag_eval_v1",
        query="library hours",
        expected_route="rag",
        should_refuse=False,
    )

    assert score_case(required, refusal).refusal_true_positive == 1
    assert score_case(ordinary, refusal).refusal_false_positive == 1


def test_missing_expected_tool_is_scored_as_failure() -> None:
    case = EvalCase(
        id="missing-tool",
        template_family="calendar_eval_v1",
        query="query calendar",
        expected_route="tool",
        expected_tool="query_calendar",
        expected_arguments={"date": "2026-09-01"},
        should_refuse=False,
    )

    score = score_case(
        case,
        AgentResponse(answer="I do not know.", status="ok"),
    )

    assert score.tool_exact_match == 0.0
    assert score.argument_f1.f1 == 0.0


def test_rescore_reuses_response_but_rejects_changed_query() -> None:
    old_case = EvalCase(
        id="eval-rescore",
        template_family="rag_eval_v1",
        query="When does B502 close?",
        expected_route="rag",
        expected_fact_slots={"closing_time": "22:00"},
        should_refuse=False,
    )
    response = AgentResponse(answer="It closes at 17:00.", status="ok")
    record = EvaluationRecord(
        case=old_case,
        response=response,
        score=score_case(old_case, response, latency_ms=12.5),
    )
    corrected = old_case.model_copy(
        update={"expected_fact_slots": {"closing_time": "17:00"}}
    )

    report = rescore_records(
        [corrected], [record], checkpoint="rescored", seed=42
    )

    assert report.records[0].response == response
    assert report.records[0].score.fact_groundedness == 1.0
    assert report.records[0].score.latency_ms == 12.5
    changed_query = corrected.model_copy(update={"query": "different"})
    with pytest.raises(ValueError, match="query changed"):
        rescore_records([changed_query], [record], checkpoint="bad")
