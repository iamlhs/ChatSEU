"""Behavioral tests for the runnable ChatSEU demo engine."""

from __future__ import annotations

import json
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from chatseu.demo.engine import (
    DeepSeekError,
    DemoConfig,
    DemoEngine,
    extract_date,
    extract_periods,
    extract_term,
    extract_week,
    route_query,
)


def _engine(**overrides: object) -> DemoEngine:
    config = DemoConfig(force_local=True, stream_delay=0, **overrides)
    return DemoEngine(config)


def test_router_separates_policy_personal_and_hybrid_questions() -> None:
    assert route_query("图书馆几点关门？").intent == "rag"
    assert route_query("成绩有疑问怎么申请复核？").intent == "rag"

    grade = route_query("查一下我 2026-fall 的成绩")
    assert grade.intent == "tool"
    assert grade.tools == ("query_grades",)

    hybrid = route_query("我 2026-fall 成绩怎么样？如果想复核该怎么申请？")
    assert hybrid.intent == "hybrid"
    assert hybrid.tools == ("query_grades",)
    assert hybrid.use_rag

    rooms = route_query("2026-09-01 九龙湖第 3-4 节有空教室吗？")
    assert rooms.intent == "tool"
    assert rooms.tools == ("query_empty_classrooms",)


def test_argument_extraction_handles_chinese_forms() -> None:
    assert extract_term("2026年秋季成绩") == "2026-fall"
    assert extract_term("2027春季") == "2027-spring"
    assert extract_week("第一周课表") == 1
    assert extract_week("第 3 周") == 3
    assert extract_periods("第3-4节") == [3, 4]
    assert extract_periods("3、4节") == [3, 4]
    assert extract_date("2026年9月1日空教室", today=date(2026, 12, 23)) == "2026-09-01"
    assert extract_date("9月15日有什么安排", today=date(2026, 12, 23)) == "2026-09-15"


def test_local_rag_answer_keeps_focused_citations() -> None:
    response = _engine().complete("图书馆几点关门？")

    assert response["route"] == "rag"
    assert response["citations"]
    assert all(citation["doc_id"].startswith("library-hours:") for citation in response["citations"])
    assert "8:00-22:00" in response["answer"]
    assert "[library-hours:1]" in response["answer"]


def test_local_tool_answer_uses_registry_and_marks_synthetic_data() -> None:
    response = _engine().complete("查一下我 2026-fall 的成绩")

    assert response["route"] == "tool"
    assert [tool["name"] for tool in response["tool_trace"]] == ["query_grades"]
    assert response["tool_trace"][0]["observation"] == "ok"
    assert "人工智能导论" in response["answer"]
    assert "synthetic_mock" in response["answer"]


def test_hybrid_question_combines_tool_and_grade_review_evidence() -> None:
    response = _engine().complete("我 2026-fall 成绩怎么样？如果想复核该怎么申请？")

    assert response["route"] == "hybrid"
    assert response["tool_trace"][0]["observation"] == "ok"
    assert {citation["doc_id"].split(":")[0] for citation in response["citations"]} == {"grade-review"}
    assert "申请期限" in response["answer"]


def test_missing_required_argument_asks_for_clarification() -> None:
    response = _engine().complete("我的成绩怎么样")

    assert response["tool_trace"][0]["observation"] == "need_clarification"
    assert "学期" in response["answer"]


def test_out_of_scope_question_does_not_call_tools_or_cite_documents() -> None:
    response = _engine().complete("食堂好吃吗")

    assert response["route"] == "chat"
    assert response["tool_trace"] == []
    assert response["citations"] == []
    assert "校园知识库" in response["answer"]


def test_deepseek_failure_before_output_falls_back_to_local_mode(monkeypatch) -> None:
    engine = DemoEngine(DemoConfig(api_key="sk-test", stream_delay=0))

    def failing_stream(*args, **kwargs):
        raise DeepSeekError("HTTP 401：invalid key")
        yield  # pragma: no cover

    monkeypatch.setattr(engine, "_deepseek_stream", failing_stream)
    events = list(engine.stream_events("图书馆几点关门？"))

    assert engine.mode == "deepseek"
    assert any(event["type"] == "notice" for event in events)
    citation_events = [event for event in events if event["type"] == "citation"]
    assert citation_events
    assert len(citation_events) == len({event["doc_id"] for event in citation_events})
    done = events[-1]
    assert done["type"] == "done"
    assert done["mode"] == "local"
    assert "8:00-22:00" in done["answer"]


def test_deepseek_tool_loop_executes_tool_and_streams_final_answer(monkeypatch) -> None:
    engine = DemoEngine(DemoConfig(api_key="sk-test", stream_delay=0))
    calls: list[dict] = []

    def fake_stream(messages, tools):
        calls.append({"messages": messages, "tools": tools})
        if len(calls) == 1:
            yield {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "query_grades",
                                        "arguments": '{"term":',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
            yield {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": '"2026-fall"}'}}
                            ]
                        }
                    }
                ]
            }
            return
        yield {"choices": [{"delta": {"content": "你的成绩"}}]}
        yield {"choices": [{"delta": {"content": "很不错。"}}]}

    monkeypatch.setattr(engine, "_deepseek_stream", fake_stream)
    events = list(engine.stream_events("查一下我 2026-fall 的成绩"))

    assert events[0]["type"] == "meta" and events[0]["route"] == "tool"
    assert [tool["name"] for tool in events if tool["type"] == "tool"] == ["query_grades"]
    assert calls[0]["tools"][0]["function"]["name"] == "query_grades"
    assert calls[1]["messages"][-1]["role"] == "tool"
    assert not any(event["type"] == "citation" for event in events)
    assert events[-1]["answer"] == "你的成绩很不错。"


def test_deepseek_streaming_http_round_trip_with_function_calling() -> None:
    requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802 - http.server naming
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            requests.append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": body,
                }
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if len(requests) == 1:
                chunks = [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_a",
                                            "type": "function",
                                            "function": {
                                                "name": "query_grades",
                                                "arguments": '{"term": "2026-fall"}',
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                ]
            else:
                chunks = [
                    {"choices": [{"delta": {"content": "你修读了 "}}]},
                    {"choices": [{"delta": {"content": "5 门课程。"}}]},
                ]
            for chunk in chunks:
                self.wfile.write(("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        engine = DemoEngine(
            DemoConfig(
                api_key="sk-test",
                base_url=f"http://127.0.0.1:{port}",
                stream_delay=0,
                timeout=10,
                trust_env=False,
            )
        )
        response = engine.complete("查一下我 2026-fall 的成绩")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert response["mode"] == "deepseek"
    assert response["answer"] == "你修读了 5 门课程。"
    assert response["tool_trace"][0]["name"] == "query_grades"
    assert response["tool_trace"][0]["observation"] == "ok"
    assert requests[0]["path"] == "/chat/completions"
    assert requests[0]["auth"] == "Bearer sk-test"
    assert requests[0]["body"]["stream"] is True
    assert requests[0]["body"]["tools"][0]["function"]["name"] == "query_grades"
    assert requests[1]["body"]["messages"][-1]["role"] == "tool"
