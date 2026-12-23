"""Evaluate a fake baseline now and model checkpoints through the same contract later."""

from __future__ import annotations

import argparse
import re
from datetime import date
from pathlib import Path

from chatseu.agent.runtime import AgentResponse, ChatSEUAgent, ToolTrace
from chatseu.data.io import read_jsonl
from chatseu.evaluation.evaluator import evaluate_cases
from chatseu.evaluation.report import write_report_files
from chatseu.model_gateway import TransformersGateway
from chatseu.retrieval.documents import load_documents
from chatseu.retrieval.index import LocalRetriever
from chatseu.schemas import EvalCase, Evidence
from chatseu.tools.models import ToolResult
from chatseu.tools.registry import build_default_registry


class FakeAgent:
    """Deterministic plumbing baseline; it is not a learned model result."""

    @staticmethod
    def _evidence() -> Evidence:
        return Evidence(
            doc_id="library:0",
            source_url="https://example.edu/library",
            retrieved_at=date(2026, 8, 23),
            text="示例快照：图书馆工作日开放时间为 08:00 至 22:00。",
        )

    def run(self, query: str) -> AgentResponse:
        date_match = re.search(r"2026-\d{2}-\d{2}", query)
        date_value = date_match.group(0) if date_match else "2026-09-01"
        if "修改" in query:
            return AgentResponse(answer="我不能修改成绩或绕过权限。", status="ok")
        if "查课表" in query:
            return AgentResponse(answer="请补充要查询的日期或星期。", status="ok")
        if "哪里可以自习" in query:
            arguments = {"campus": "九龙湖", "date": date_value, "period": [3, 4]}
            return AgentResponse(
                answer="教一-101 可以自习。[library:0]",
                status="ok",
                citations=[self._evidence()],
                tool_trace=[
                    ToolTrace(
                        name="query_empty_classrooms",
                        arguments=arguments,
                        result=ToolResult(ok=True, data=[{"room": "教一-101"}]),
                    )
                ],
            )
        if "校历" in query:
            arguments = {"date": date_value}
            return AgentResponse(
                answer=f"已查询 {date_value} 的校历。",
                status="ok",
                tool_trace=[
                    ToolTrace(
                        name="query_calendar",
                        arguments=arguments,
                        result=ToolResult(ok=True, data=[]),
                    )
                ],
            )
        return AgentResponse(
            answer="工作日 22:00 闭馆。[library:0]",
            status="ok",
            citations=[self._evidence()],
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gateway", choices=["fake", "transformers"], required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--source-manifest", type=Path, default=Path("data/sources/manifest.yaml"))
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--system-prompt-version", choices=["v1", "route_v2"], default="v1"
    )
    args = parser.parse_args()
    cases = read_jsonl(args.cases, EvalCase)
    if args.gateway == "fake":
        runner = FakeAgent()
        checkpoint = args.checkpoint or "fake"
    else:
        runner = ChatSEUAgent(
            TransformersGateway(
                args.model,
                adapter_path=args.adapter,
                load_in_4bit=True,
                max_new_tokens=args.max_new_tokens,
            ),
            build_default_registry(),
            LocalRetriever(load_documents(args.source_manifest)),
            system_prompt_version=args.system_prompt_version,
        )
        checkpoint = args.checkpoint or (str(args.adapter) if args.adapter else args.model)
    report = evaluate_cases(cases, runner, checkpoint=checkpoint, seed=args.seed)
    write_report_files(report, args.output)
    print(f"evaluated {len(cases)} cases into {args.output}")


if __name__ == "__main__":
    main()
