"""ChatSEU campus QA demo engine.

The demo keeps the boundaries described in the interview notes: a deterministic
router decides whether a question may use campus tools and/or retrieved policy
documents, tools run through the existing validated registry, and every answer
keeps citations and a tool trace. When ``DEEPSEEK_API_KEY`` is configured the
engine calls DeepSeek's OpenAI-compatible streaming API with native function
calling; otherwise it falls back to a local rule + TF-IDF extractive mode so the
demo still runs end to end.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterator, Literal

import httpx

from chatseu.demo.infra.cache import CacheBackend
from chatseu.retrieval.documents import DocumentChunk, load_documents
from chatseu.retrieval.index import LocalRetriever
from chatseu.schemas import Evidence
from chatseu.tools.mock_data import (
    CalendarArguments,
    EmptyClassroomsArguments,
    GradesArguments,
    ScheduleArguments,
    query_calendar,
    query_empty_classrooms,
    query_grades,
    query_schedule,
)
from chatseu.tools.models import ToolResult, ToolSpec
from chatseu.tools.registry import ToolRegistry

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = PROJECT_ROOT / "data" / "sources" / "manifest.yaml"

Event = dict[str, Any]
RouteIntent = Literal["chat", "rag", "tool", "hybrid"]

EXAMPLES: list[dict[str, str]] = [
    {"text": "图书馆几点关门？", "tag": "知识检索", "icon": "book"},
    {"text": "借的书什么时候能续借？", "tag": "借阅规则", "icon": "clock"},
    {"text": "成绩有疑问怎么申请复核？", "tag": "办事流程", "icon": "check"},
    {"text": "查一下我 2026-fall 的成绩", "tag": "成绩查询", "icon": "chart"},
    {"text": "我想看第 1 周的课表", "tag": "课表查询", "icon": "calendar"},
    {"text": "2026-09-01 九龙湖第 3-4 节有空教室吗？", "tag": "空教室", "icon": "door"},
    {"text": "2026-09-15 有什么安排？", "tag": "日程查询", "icon": "spark"},
    {"text": "我 2026-fall 成绩怎么样？如果想复核该怎么申请？", "tag": "组合任务", "icon": "layers"},
]

FEATURED_PROMPTS = [
    "图书馆几点关门？",
    "查一下我 2026-fall 的成绩",
    "我想看第 1 周的课表",
    "我 2026-fall 成绩怎么样？如果想复核该怎么申请？",
]

TOOL_DESCRIPTIONS: dict[str, str] = {
    "query_calendar": "查询指定日期的校园日程事件（演示用合成数据）。参数 date 使用 YYYY-MM-DD 格式。",
    "query_schedule": "查询指定教学周的课表（演示用合成数据）。参数 week 为 1-20 的整数。",
    "query_grades": "查询指定学期的成绩（演示用合成数据）。参数 term 形如 2026-fall 或 2027-spring。",
    "query_empty_classrooms": (
        "查询指定校区、日期和节次的空闲教室（演示用合成数据）。"
        "campus 取值：九龙湖、四牌楼、丁家桥、无锡；date 使用 YYYY-MM-DD；period 为节次整数列表，如 [3, 4]。"
    ),
}

ROUTE_LABELS: dict[str, str] = {
    "chat": "自由对话",
    "rag": "知识库检索",
    "tool": "工具调用",
    "hybrid": "工具 + 知识库",
}

_CAMPUSES = ("九龙湖", "四牌楼", "丁家桥", "无锡")

_EMPTY_ROOM_RE = re.compile(r"空教室|空闲教室|没课的?教室|空着的?教室|自习教室|哪里.{0,4}自习|教室.{0,3}(空闲|空)")
_SCHEDULE_RE = re.compile(r"课表|课程表|有什么课|哪些课|上课安排|课程安排")
_GRADES_RE = re.compile(
    r"(?:我的|查|查询|查查|看看|看|我).{0,16}成绩"
    r"|(?:20\d{2}|fall|spring|秋季|春季).{0,8}成绩"
    r"|成绩.{0,6}(?:怎么样|如何|多少|查询|单|绩点|查)"
    r"|绩点|gpa|挂科",
    re.IGNORECASE,
)
_RAG_RE = re.compile(
    r"图书馆|图书|借书|借阅|续借|预约|开放时间|闭馆|开门|关门|几点关|自习室|阅览室|"
    r"复核|异议|疑问|成绩变更|校历|开学|放假|考试周|有哪些校区|几个校区|校区分布|校区概况|"
    r"教学楼|教室开放|博雅楼|无锡|选课|教务|chatseu",
    re.IGNORECASE,
)
_CALENDAR_HINT_RE = re.compile(r"日程|安排|事件|活动")
_LIBRARY_HINT_RE = re.compile(r"图书馆|借阅|开放时间|闭馆")
# Metadata pre-filter: restrict retrieval to the source documents a topic belongs to.
_TOPIC_FILTERS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"复核|异议|疑问|成绩变更|申诉"), ("grade-review",)),
    (re.compile(r"无锡|博雅楼"), ("wuxi-classrooms",)),
    (
        re.compile(r"校历|开学|放假|考试周|学期时间|学期安排|第一学期|第二学期|上课时间"),
        ("academic-calendar",),
    ),
    (
        re.compile(r"图书馆|借阅|借书|续借|预约|开放时间|闭馆|阅览室|自习室|开门|关门|几点关"),
        ("library-hours", "library-borrowing"),
    ),
)
_DATE_FULL_RE = re.compile(r"(20\d{2})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})\s*[日号]?")
_DATE_MD_RE = re.compile(r"(?<!\d)(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]")
_WEEK_RE = re.compile(r"第?\s*([0-9]{1,2}|[一二三四五六七八九十]{1,3})\s*周")
_TERM_RE = re.compile(r"(20\d{2})\s*[-_/年]?\s*(fall|spring|秋季|春季|秋|春)", re.IGNORECASE)
_PERIOD_RE = re.compile(r"第?\s*([0-9]{1,2}(?:\s*[-~—–至到、,，]\s*[0-9]{1,2})*)\s*节")

_META_BODY_RE = re.compile(r"^\s*(本文件整理自|本文件依据)")
_WEEKDAYS = {
    "Monday": "周一",
    "Tuesday": "周二",
    "Wednesday": "周三",
    "Thursday": "周四",
    "Friday": "周五",
    "Saturday": "周六",
    "Sunday": "周日",
}
_CN_NUMBERS = {
    "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
    "十一": 11, "十二": 12, "十三": 13, "十四": 14, "十五": 15,
    "十六": 16, "十七": 17, "十八": 18, "十九": 19, "二十": 20,
}


class DeepSeekError(RuntimeError):
    """A user-presentable failure while talking to the DeepSeek API."""


def load_env_file(path: Path) -> None:
    """Load ``KEY=VALUE`` pairs without overriding the real environment."""

    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class DemoConfig:
    """Runtime settings resolved from environment variables and ``.env``."""

    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    force_local: bool = False
    temperature: float = 0.3
    max_tokens: int = 1200
    timeout: float = 60.0
    retrieval_k: int = 4
    max_tool_steps: int = 3
    stream_delay: float = 0.008
    trust_env: bool = True
    # Backend infrastructure (local fallbacks run out of the box).
    state_db: str = ":memory:"
    redis_url: str = ""
    cache_ttl: float = 60.0
    cache_max_entries: int = 256
    rate_limit_limit: int = 30
    rate_limit_window: float = 60.0
    max_concurrent: int = 8
    idempotency_ttl: float = 300.0
    stale_after: float = 300.0
    outbox_poll_interval: float = 1.0
    checkpoint_interval_events: int = 8

    @classmethod
    def from_env(cls) -> "DemoConfig":
        load_env_file(PROJECT_ROOT / ".env")
        load_env_file(Path.cwd() / ".env")

        def _number(name: str, default: float) -> float:
            try:
                return float(os.environ.get(name, str(default)))
            except ValueError:
                return default

        raw_state_db = os.environ.get("CHATSEU_STATE_DB", "").strip()
        if raw_state_db:
            state_path = Path(raw_state_db)
            state_db = str(state_path if state_path.is_absolute() else PROJECT_ROOT / state_path)
        else:
            state_db = str(PROJECT_ROOT / "data" / "demo_state.sqlite3")
        mode = os.environ.get("CHATSEU_DEMO_MODE", "").strip().lower()
        force_local = mode == "local" or os.environ.get("CHATSEU_DEMO_FORCE_LOCAL", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        return cls(
            api_key=os.environ.get("DEEPSEEK_API_KEY", "").strip(),
            base_url=(os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip().rstrip("/") or "https://api.deepseek.com"),
            model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat",
            force_local=force_local,
            temperature=_number("CHATSEU_DEMO_TEMPERATURE", 0.3),
            max_tokens=int(_number("CHATSEU_DEMO_MAX_TOKENS", 1200)),
            timeout=_number("CHATSEU_DEMO_TIMEOUT", 60.0),
            stream_delay=_number("CHATSEU_DEMO_STREAM_DELAY", 0.008),
            state_db=state_db,
            redis_url=os.environ.get("REDIS_URL", "").strip(),
            cache_ttl=_number("CHATSEU_CACHE_TTL", 60.0),
            cache_max_entries=int(_number("CHATSEU_CACHE_MAX_ENTRIES", 256)),
            rate_limit_limit=int(_number("CHATSEU_RATE_LIMIT", 30)),
            rate_limit_window=_number("CHATSEU_RATE_WINDOW", 60.0),
            max_concurrent=int(_number("CHATSEU_MAX_CONCURRENT", 8)),
            idempotency_ttl=_number("CHATSEU_IDEMPOTENCY_TTL", 300.0),
            stale_after=_number("CHATSEU_TASK_STALE_AFTER", 300.0),
            outbox_poll_interval=_number("CHATSEU_OUTBOX_POLL_INTERVAL", 1.0),
            checkpoint_interval_events=int(_number("CHATSEU_CHECKPOINT_EVERY", 8)),
        )


@dataclass(frozen=True)
class RouteDecision:
    """Deterministic boundary for tools, retrieval and free chat."""

    intent: RouteIntent
    tools: tuple[str, ...] = ()
    use_rag: bool = False
    reason: str = ""

    @property
    def label(self) -> str:
        return ROUTE_LABELS[self.intent]


def extract_date(text: str, today: date | None = None) -> str | None:
    """Extract an ISO date from common Chinese and numeric expressions."""

    today = today or date.today()
    if re.search(r"今天|今日", text):
        return today.isoformat()
    if re.search(r"明天", text):
        return date.fromordinal(today.toordinal() + 1).isoformat()
    if re.search(r"后天", text):
        return date.fromordinal(today.toordinal() + 2).isoformat()
    match = _DATE_FULL_RE.search(text)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)), int(match.group(3))).isoformat()
        except ValueError:
            return None
    match = _DATE_MD_RE.search(text)
    if match:
        try:
            return date(today.year, int(match.group(1)), int(match.group(2))).isoformat()
        except ValueError:
            return None
    return None


def extract_term(text: str) -> str | None:
    """Normalize expressions like ``2026年秋季`` or ``2026-fall`` to ``2026-fall``."""

    match = _TERM_RE.search(text)
    if not match:
        return None
    season = match.group(2).lower()
    suffix = "fall" if season in {"fall", "秋", "秋季"} else "spring"
    return f"{match.group(1)}-{suffix}"


def extract_week(text: str) -> int | None:
    """Extract a teaching week from ``第 1 周`` or ``第一周``."""

    match = _WEEK_RE.search(text)
    if not match:
        return None
    raw = match.group(1)
    if raw.isdigit():
        return int(raw)
    return _CN_NUMBERS.get(raw)


def extract_periods(text: str) -> list[int] | None:
    """Parse ``第 3-4 节`` / ``3、4 节`` into a sorted list of periods."""

    match = _PERIOD_RE.search(text)
    if not match:
        return None
    parts = re.split(r"\s*([-~—–至到、,，])\s*", match.group(1))
    periods: list[int] = []
    index = 0
    while index < len(parts):
        token = parts[index].strip()
        if not token.isdigit():
            index += 1
            continue
        current = int(token)
        if (
            index + 2 < len(parts)
            and parts[index + 1] in "-~—–至到"
            and parts[index + 2].strip().isdigit()
        ):
            end = int(parts[index + 2].strip())
            if end < current:
                current, end = end, current
            periods.extend(range(current, end + 1))
            index += 3
            continue
        periods.append(current)
        index += 2
    valid = sorted({period for period in periods if 1 <= period <= 12})
    return valid or None


def extract_campus(text: str) -> str | None:
    """Return the first recognized campus name mentioned in the text."""

    positions = [(text.find(name), name) for name in _CAMPUSES if name in text]
    if not positions:
        return None
    positions.sort()
    return positions[0][1]


def route_query(query: str, *, today: date | None = None) -> RouteDecision:
    """Decide which capabilities a question may use before any model call."""

    text = query.strip()
    tools: list[str] = []
    reasons: list[str] = []
    if _EMPTY_ROOM_RE.search(text):
        tools.append("query_empty_classrooms")
        reasons.append("空教室查询")
    if _SCHEDULE_RE.search(text):
        tools.append("query_schedule")
        reasons.append("课表查询")
    if _GRADES_RE.search(text):
        tools.append("query_grades")
        reasons.append("成绩查询")
    if (
        extract_date(text, today) is not None
        and _CALENDAR_HINT_RE.search(text)
        and not _LIBRARY_HINT_RE.search(text)
    ):
        tools.append("query_calendar")
        reasons.append("指定日期日程")
    use_rag = bool(_RAG_RE.search(text))
    if tools and use_rag:
        intent: RouteIntent = "hybrid"
    elif tools:
        intent = "tool"
    elif use_rag:
        intent = "rag"
    else:
        intent = "chat"
    reason_parts: list[str] = []
    if reasons:
        reason_parts.append("工具：" + "、".join(reasons))
    if use_rag:
        reason_parts.append("命中校园政策/规则关键词")
    if not reason_parts:
        reason_parts.append("未命中工具或知识库关键词")
    return RouteDecision(intent=intent, tools=tuple(tools), use_rag=use_rag, reason="；".join(reason_parts))


def build_demo_registry() -> ToolRegistry:
    """Build the existing synthetic campus tools with demo-friendly Chinese descriptions."""

    return ToolRegistry(
        [
            ToolSpec(
                name="query_calendar",
                description=TOOL_DESCRIPTIONS["query_calendar"],
                argument_model=CalendarArguments,
                handler=query_calendar,
            ),
            ToolSpec(
                name="query_schedule",
                description=TOOL_DESCRIPTIONS["query_schedule"],
                argument_model=ScheduleArguments,
                handler=query_schedule,
            ),
            ToolSpec(
                name="query_grades",
                description=TOOL_DESCRIPTIONS["query_grades"],
                argument_model=GradesArguments,
                handler=query_grades,
            ),
            ToolSpec(
                name="query_empty_classrooms",
                description=TOOL_DESCRIPTIONS["query_empty_classrooms"],
                argument_model=EmptyClassroomsArguments,
                handler=query_empty_classrooms,
            ),
        ]
    )


def _observation(result: ToolResult) -> str:
    if result.ok:
        return "empty_result" if result.data in (None, [], {}) else "ok"
    mapping = {
        "VALIDATION_ERROR": "invalid_param",
        "UNKNOWN_TOOL": "unknown_tool",
        "EXECUTION_ERROR": "execution_error",
        "INVALID_ARGUMENTS": "invalid_param",
        "TOOL_NOT_ALLOWED": "tool_not_allowed",
        "DUPLICATE_CALL": "duplicate_call",
    }
    return mapping.get(result.error_code or "", "error")


def _clean_history(history: list[dict[str, str]] | None) -> list[dict[str, str]]:
    cleaned: list[dict[str, str]] = []
    for item in (history or [])[-6:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = str(item.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            cleaned.append({"role": role, "content": content[:4000]})
    return cleaned


class DemoEngine:
    """Stream campus QA events with bounded tools, RAG citations and DeepSeek."""

    def __init__(
        self,
        config: DemoConfig | None = None,
        *,
        manifest_path: Path | None = None,
        cache: CacheBackend | None = None,
        cache_ttl: float | None = None,
    ) -> None:
        self.config = config or DemoConfig()
        self.manifest_path = manifest_path or MANIFEST_PATH
        self.chunks: list[DocumentChunk] = load_documents(self.manifest_path)
        self.retriever = LocalRetriever(self.chunks)
        self.registry = build_demo_registry()
        self._cache = cache
        self._cache_ttl = self.config.cache_ttl if cache_ttl is None else cache_ttl

    @property
    def mode(self) -> Literal["deepseek", "local"]:
        if self.config.force_local or not self.config.api_key:
            return "local"
        return "deepseek"

    @property
    def model_name(self) -> str:
        return self.config.model if self.mode == "deepseek" else "local-rule-rag"

    def status(self) -> dict[str, Any]:
        """Describe the active mode, knowledge sources, tools and examples."""

        sources: list[dict[str, Any]] = []
        seen: dict[str, dict[str, Any]] = {}
        for chunk in self.chunks:
            key = chunk.doc_id.split(":", 1)[0]
            if key not in seen:
                heading, _ = self._split_heading(chunk.text)
                entry = {
                    "key": key,
                    "title": heading or key,
                    "url": chunk.source_url,
                    "retrieved_at": chunk.retrieved_at.isoformat(),
                    "chunks": 0,
                }
                seen[key] = entry
                sources.append(entry)
            seen[key]["chunks"] += 1
        configured = bool(self.config.api_key) and not self.config.force_local
        if self.mode == "deepseek":
            notice = "已连接 DeepSeek API，将使用大模型 + 工具调用 + RAG 回答。"
        elif self.config.api_key and self.config.force_local:
            notice = "已配置 DeepSeek，但 CHATSEU_DEMO_FORCE_LOCAL 已开启，当前使用本地演示模式。"
        else:
            notice = "未检测到 DEEPSEEK_API_KEY，当前使用本地规则 + TF-IDF 检索演示模式；配置后将自动启用 DeepSeek。"
        return {
            "mode": self.mode,
            "model": self.model_name,
            "deepseek_configured": configured,
            "notice": notice,
            "knowledge_chunks": len(self.chunks),
            "sources": sources,
            "tools": [
                {"name": name, "description": TOOL_DESCRIPTIONS[name]}
                for name in ("query_calendar", "query_schedule", "query_grades", "query_empty_classrooms")
            ],
            "examples": EXAMPLES,
            "featured": FEATURED_PROMPTS,
            "route_labels": ROUTE_LABELS,
        }

    # ------------------------------------------------------------------ RAG

    @staticmethod
    def _split_heading(text: str) -> tuple[str, str]:
        lines = text.strip().splitlines()
        if lines and lines[0].startswith("#"):
            return lines[0].lstrip("#").strip(), "\n".join(lines[1:]).strip()
        return "", text.strip()

    @classmethod
    def _is_meta_chunk(cls, text: str) -> bool:
        _, body = cls._split_heading(text)
        return bool(_META_BODY_RE.match(body)) or "仅供开发测试" in text

    @staticmethod
    def _doc_order(evidence: Evidence) -> tuple[str, int]:
        key, _, index = evidence.doc_id.partition(":")
        try:
            return key, int(index)
        except ValueError:
            return key, 0

    def _knowledge_version(self) -> str:
        try:
            stat = self.manifest_path.stat()
            return f"{stat.st_mtime_ns}:{stat.st_size}"
        except OSError:
            return "0"

    def _select_evidence_uncached(self, query: str, limit: int) -> list[Evidence]:
        allowed_keys: set[str] = set()
        for pattern, keys in _TOPIC_FILTERS:
            if pattern.search(query):
                allowed_keys.update(keys)
        scored = self.retriever.search_scored(query, len(self.chunks))
        candidates = [
            (evidence, score)
            for evidence, score in scored
            if score >= 0.03
            and not self._is_meta_chunk(evidence.text)
            and (not allowed_keys or evidence.doc_id.split(":", 1)[0] in allowed_keys)
        ]
        if not candidates:
            return []
        top_evidence, top_score = candidates[0]
        primary_key = top_evidence.doc_id.split(":", 1)[0]
        floor = max(0.03, top_score * 0.5)
        selected = [
            evidence
            for evidence, score in candidates
            if (evidence.doc_id.split(":", 1)[0] == primary_key and score >= floor)
            or score >= top_score * 0.92
        ]
        selected.sort(key=self._doc_order)
        return selected[:limit]

    def select_evidence(self, query: str, *, k: int | None = None) -> list[Evidence]:
        """Retrieve focused evidence, using cache-aside with manifest-versioned keys."""

        limit = k or self.config.retrieval_k
        if self._cache is None:
            return self._select_evidence_uncached(query, limit)
        cache_key = f"rag:{self._knowledge_version()}:{limit}:{' '.join(query.split())}"
        cached = self._cache.get_or_set(
            cache_key,
            lambda: [item.model_dump(mode="json") for item in self._select_evidence_uncached(query, limit)],
            ttl=self._cache_ttl,
        )
        return [Evidence.model_validate(item) for item in (cached or [])]

    def _citation_payload(self, evidence: Evidence) -> dict[str, Any]:
        heading, body = self._split_heading(evidence.text)
        snippet = re.sub(r"\s+", " ", body).strip()
        if len(snippet) > 180:
            snippet = snippet[:180] + "…"
        return {
            "doc_id": evidence.doc_id,
            "title": heading or evidence.doc_id,
            "snippet": snippet,
            "source_url": evidence.source_url,
            "retrieved_at": evidence.retrieved_at.isoformat(),
            "text": evidence.text,
        }

    # -------------------------------------------------------------- DeepSeek

    def _system_prompt(self, citations: list[Evidence], route: RouteDecision) -> str:
        evidence_blocks = []
        for evidence in citations:
            heading, _ = self._split_heading(evidence.text)
            evidence_blocks.append(
                f"[{evidence.doc_id}] {heading or evidence.doc_id}"
                f"（来源：{evidence.source_url}，抓取日期：{evidence.retrieved_at.isoformat()}）\n"
                f"{evidence.text}"
            )
        evidence_block = "\n\n---\n\n".join(evidence_blocks) or "（本次没有检索到相关资料）"
        if route.intent == "tool":
            route_hint = (
                f"本次仅开放以下候选工具：{', '.join(route.tools)}。"
                "涉及个人成绩、课表、空教室或指定日期日程时必须调用工具，不得凭空编造数据；"
                "缺少必填参数时先向用户追问，不要猜测；工具返回 synthetic_mock 演示数据时，回答中要明确提醒用户这是演示数据。"
            )
        elif route.intent == "hybrid":
            route_hint = (
                f"本次同时提供了校园资料与候选工具：{', '.join(route.tools)}。"
                "如需查询个人数据请先调用工具，再结合资料回答规则/流程问题；"
                "只引用真正支撑结论的资料编号，工具数据要注明是 synthetic_mock 演示数据。"
            )
        elif route.intent == "rag":
            route_hint = (
                "本次没有开放工具，请仅依据【参考资料】回答；"
                "每个关键结论后用方括号标注资料编号（例如 [library-hours:1]），资料不足时明确说明。"
            )
        else:
            route_hint = (
                "本次没有检索到资料，也没有开放工具。若是问候或通用问题请友好回应；"
                "若超出校园助手能力范围，请说明能力边界并给出可以提问的方向。"
            )
        return (
            "你是 ChatSEU 校园智能助手，面向东南大学师生提供校园问答服务。"
            f"今天是 {date.today().isoformat()}。\n"
            "回答要求：使用简洁、友好、结构清晰的中文，可使用 Markdown 列表、表格和加粗；"
            "不要编造资料中没有的网址、日期或规则；不要泄露隐私，也不要承诺修改成绩或代替教务操作。\n"
            f"路由说明：{route_hint}\n\n"
            f"【参考资料】\n{evidence_block}"
        )

    def _deepseek_stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> Iterator[dict[str, Any]]:
        url = f"{self.config.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": True,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        try:
            with httpx.Client(timeout=self.config.timeout, trust_env=self.config.trust_env) as client:
                with client.stream("POST", url, headers=headers, json=payload) as response:
                    if response.status_code >= 400:
                        body = response.read().decode("utf-8", errors="replace")[:400]
                        raise DeepSeekError(f"HTTP {response.status_code}：{body}")
                    for line in response.iter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(chunk, dict) and chunk.get("error"):
                            error = chunk["error"]
                            message = error.get("message", str(error)) if isinstance(error, dict) else str(error)
                            raise DeepSeekError(message)
                        if isinstance(chunk, dict):
                            yield chunk
        except DeepSeekError:
            raise
        except httpx.TimeoutException as exc:
            raise DeepSeekError("请求 DeepSeek 超时，请检查网络或稍后重试") from exc
        except httpx.HTTPError as exc:
            raise DeepSeekError(f"无法连接 DeepSeek：{exc}") from exc

    def _deepseek_events(
        self,
        query: str,
        history: list[dict[str, str]],
        route: RouteDecision,
        meta: Event,
    ) -> Iterator[Event]:
        citations = self.select_evidence(query) if route.use_rag else []
        citation_payloads = [self._citation_payload(evidence) for evidence in citations]
        for payload in citation_payloads:
            yield {"type": "citation", **payload}

        tool_schemas = [
            schema for schema in self.registry.schemas() if schema["function"]["name"] in route.tools
        ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt(citations, route)},
            *history,
            {"role": "user", "content": query},
        ]
        trace: list[dict[str, Any]] = []
        blocked: set[str] = set()
        answer_parts: list[str] = []
        emitted_token = False
        status = "ok"
        answer = ""

        try:
            for step in range(self.config.max_tool_steps + 1):
                allow_tools = bool(tool_schemas) and step < self.config.max_tool_steps
                round_content: list[str] = []
                tool_calls: dict[int, dict[str, Any]] = {}
                for chunk in self._deepseek_stream(messages, tool_schemas if allow_tools else None):
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content")
                    if text:
                        round_content.append(text)
                        answer_parts.append(text)
                        emitted_token = True
                        yield {"type": "token", "text": text}
                    for raw_call in delta.get("tool_calls") or []:
                        index = int(raw_call.get("index", 0))
                        slot = tool_calls.setdefault(
                            index,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if raw_call.get("id"):
                            slot["id"] = raw_call["id"]
                        function = raw_call.get("function") or {}
                        if function.get("name"):
                            slot["function"]["name"] += function["name"]
                        if function.get("arguments"):
                            slot["function"]["arguments"] += function["arguments"]

                if not tool_calls:
                    break

                ordered = [tool_calls[index] for index in sorted(tool_calls)]
                normalized_calls: list[dict[str, Any]] = []
                for position, call in enumerate(ordered):
                    function = call["function"]
                    name = str(function.get("name", "")).strip()
                    raw_arguments = str(function.get("arguments", "")).strip() or "{}"
                    call_id = call.get("id") or f"call_{step}_{position}"
                    normalized_calls.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": raw_arguments},
                        }
                    )
                messages.append(
                    {
                        "role": "assistant",
                        "content": "".join(round_content),
                        "tool_calls": normalized_calls,
                    }
                )

                for normalized in normalized_calls:
                    function = normalized["function"]
                    name = function["name"]
                    raw_arguments = function["arguments"]
                    call_id = normalized["id"]
                    try:
                        parsed = json.loads(raw_arguments)
                        arguments = parsed if isinstance(parsed, dict) else None
                    except json.JSONDecodeError:
                        arguments = None

                    if arguments is None:
                        result = ToolResult(
                            ok=False,
                            error_code="INVALID_ARGUMENTS",
                            message="工具参数不是合法的 JSON 对象，请修正后重试。",
                        )
                        event_arguments: Any = raw_arguments
                    else:
                        event_arguments = arguments
                        fingerprint = hashlib.md5(
                            f"{name}:{json.dumps(arguments, ensure_ascii=False, sort_keys=True)}".encode("utf-8")
                        ).hexdigest()
                        if name not in route.tools:
                            result = ToolResult(
                                ok=False,
                                error_code="TOOL_NOT_ALLOWED",
                                message="该工具不在本次候选工具列表中。",
                            )
                        elif fingerprint in blocked:
                            result = ToolResult(
                                ok=False,
                                error_code="DUPLICATE_CALL",
                                message="相同工具与参数已经调用过，请基于已有结果回答或向用户澄清，不要重复调用。",
                            )
                        else:
                            blocked.add(fingerprint)
                            result = self.registry.execute(name, arguments)

                    observation = _observation(result)
                    trace_event: Event = {
                        "type": "tool",
                        "name": name,
                        "arguments": event_arguments,
                        "ok": result.ok,
                        "observation": observation,
                        "data": result.data,
                        "error_code": result.error_code,
                        "message": result.message,
                        "provenance": result.provenance,
                    }
                    trace.append(trace_event)
                    yield trace_event
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": json.dumps(result.model_dump(mode="json"), ensure_ascii=False),
                        }
                    )
        except DeepSeekError as exc:
            if not emitted_token and not trace:
                yield {
                    "type": "notice",
                    "message": f"DeepSeek 调用失败，已自动切换到本地演示模式：{exc}",
                }
                yield {**meta, "mode": "local", "model": "local-rule-rag"}
                yield from self._local_events(
                    query,
                    history,
                    route,
                    preloaded_citations=citations,
                    emit_citations=False,
                )
                return
            yield {"type": "notice", "message": f"DeepSeek 响应中断：{exc}"}
            status = "degraded"
            answer = "".join(answer_parts).strip()
            if not answer:
                answer = (
                    "DeepSeek 在工具调用后响应失败，已获取工具返回结果但未能生成最终回答，请稍后重试。"
                    if trace
                    else "抱歉，DeepSeek 响应中断，请稍后重试。"
                )
            yield {
                "type": "done",
                "answer": answer,
                "status": status,
                "mode": "deepseek",
                "model": self.config.model,
                "route": route.intent,
                "route_label": route.label,
                "citations": citation_payloads,
                "tool_trace": trace,
            }
            return

        answer = "".join(answer_parts).strip()
        if not answer:
            answer = "抱歉，我暂时没有生成有效回答，请换一种问法再试一次。"
            status = "degraded"
        yield {
            "type": "done",
            "answer": answer,
            "status": status,
            "mode": "deepseek",
            "model": self.config.model,
            "route": route.intent,
            "route_label": route.label,
            "citations": citation_payloads,
            "tool_trace": trace,
        }

    # ----------------------------------------------------------- Local mode

    def _local_arg_extraction(self, name: str, query: str) -> tuple[dict[str, Any] | None, str | None]:
        if name == "query_grades":
            term = extract_term(query)
            if term is None:
                return None, "查询成绩需要指定学期，例如「查一下我 2026-fall 的成绩」或「2027-spring 的成绩怎么样」。"
            return {"term": term}, None
        if name == "query_schedule":
            week = extract_week(query)
            if week is None:
                return None, "查询课表需要指定教学周，例如「我想看第 1 周的课表」。"
            if not 1 <= week <= 20:
                return None, "教学周应在 1–20 之间，请换一个周次再问我。"
            return {"week": week}, None
        if name == "query_empty_classrooms":
            campus = extract_campus(query)
            date_text = extract_date(query)
            periods = extract_periods(query)
            missing = []
            if not campus:
                missing.append("校区（九龙湖 / 四牌楼 / 丁家桥 / 无锡）")
            if not date_text:
                missing.append("日期（如 2026-09-01）")
            if not periods:
                missing.append("节次（如第 3-4 节）")
            if missing:
                return None, "查询空教室还需要：" + "、".join(missing) + "。例如：「2026-09-01 九龙湖 第 3-4 节有空教室吗？」"
            return {"campus": campus, "date": date_text, "period": periods}, None
        if name == "query_calendar":
            date_text = extract_date(query)
            if date_text is None:
                return None, "请告诉我具体日期（如 2026-09-01），我来帮你查当天的日程安排。"
            return {"date": date_text}, None
        return None, f"未注册的工具：{name}"

    @staticmethod
    def _tool_provenance_note(name: str) -> str:
        return f"\n\n> 数据来源：`{name}` 工具 · synthetic_mock（演示用合成数据，非真实教务记录）"

    def _format_tool_result(self, name: str, arguments: dict[str, Any], data: Any) -> str:
        rows: list[dict[str, Any]] = data if isinstance(data, list) else []
        if name == "query_grades":
            term = arguments["term"]
            if not rows:
                return (
                    f"没有查询到 **{term}** 学期的成绩记录。\n\n"
                    "目前演示数据包含 `2026-fall` 与 `2027-spring` 两个学期，可以确认学期名称后再问我。"
                )
            table = "\n".join(f"| {item.get('course', '')} | {item.get('grade', '')} |" for item in rows)
            return (
                f"我帮你查到了 **{term}** 学期的成绩（演示用合成数据，非真实教务记录）：\n\n"
                "| 课程 | 成绩 |\n| --- | --- |\n"
                f"{table}\n\n共 **{len(rows)}** 门课程。"
                + self._tool_provenance_note(name)
            )
        if name == "query_schedule":
            week = arguments["week"]
            if not rows:
                return f"第 **{week}** 周暂时没有查询到课表记录。" + self._tool_provenance_note(name)
            table = "\n".join(
                "| {weekday} | 第 {period} 节 | {course} | {room} |".format(
                    weekday=_WEEKDAYS.get(str(item.get("weekday", "")), str(item.get("weekday", ""))),
                    period="-".join(str(p) for p in item.get("period", [])),
                    course=item.get("course", ""),
                    room=item.get("room", ""),
                )
                for item in rows
            )
            return (
                f"这是第 **{week}** 周的课表（演示用合成数据，非真实教务记录）：\n\n"
                "| 星期 | 节次 | 课程 | 教室 |\n| --- | --- | --- | --- |\n"
                f"{table}"
                + self._tool_provenance_note(name)
            )
        if name == "query_empty_classrooms":
            if not rows:
                return (
                    f"在 **{arguments['campus']}** 校区 **{arguments['date']}** 第 "
                    f"**{'、'.join(str(p) for p in arguments['period'])}** 节暂未找到空闲教室。"
                    "可以换一个日期、节次或校区再试试。"
                )
            table = "\n".join(
                "| {campus} | {date} | 第 {period} 节 | {room} |".format(
                    campus=item.get("campus", ""),
                    date=item.get("date", ""),
                    period="-".join(str(p) for p in item.get("period", [])),
                    room=item.get("room", ""),
                )
                for item in rows
            )
            return (
                f"为你找到 **{arguments['campus']}** 校区 **{arguments['date']}** 的空闲教室"
                "（演示用合成数据，非真实教务记录）：\n\n"
                "| 校区 | 日期 | 节次 | 教室 |\n| --- | --- | --- | --- |\n"
                f"{table}"
                + self._tool_provenance_note(name)
            )
        if name == "query_calendar":
            if not rows:
                return (
                    f"**{arguments['date']}** 当天没有查询到日程安排（演示用合成数据）。"
                    + self._tool_provenance_note(name)
                )
            lines = "\n".join(
                f"- **{item.get('date', arguments['date'])}**：{item.get('event', '')}" for item in rows
            )
            return (
                f"**{arguments['date']}** 的日程安排如下（演示用合成数据）：\n\n"
                f"{lines}"
                + self._tool_provenance_note(name)
            )
        return json.dumps(data, ensure_ascii=False)

    def _local_tool_answers(self, query: str, route: RouteDecision) -> tuple[list[str], list[Event]]:
        answers: list[str] = []
        events: list[Event] = []
        for name in route.tools:
            arguments, missing_message = self._local_arg_extraction(name, query)
            if arguments is None:
                events.append(
                    {
                        "type": "tool",
                        "name": name,
                        "arguments": {},
                        "ok": False,
                        "observation": "need_clarification",
                        "data": None,
                        "error_code": None,
                        "message": missing_message,
                        "provenance": None,
                    }
                )
                answers.append(missing_message or "还需要补充一些信息。")
                continue
            result = self.registry.execute(name, arguments)
            observation = _observation(result)
            events.append(
                {
                    "type": "tool",
                    "name": name,
                    "arguments": arguments,
                    "ok": result.ok,
                    "observation": observation,
                    "data": result.data,
                    "error_code": result.error_code,
                    "message": result.message,
                    "provenance": result.provenance,
                }
            )
            if result.ok:
                answers.append(self._format_tool_result(name, arguments, result.data))
            else:
                answers.append(
                    f"查询未能完成（{result.error_code or 'ERROR'}）：{result.message or '工具执行失败，请稍后重试。'}"
                )
        return answers, events

    def _local_rag_answer(self, citations: list[Evidence]) -> str:
        blocks: list[str] = []
        for evidence in citations[:3]:
            heading, body = self._split_heading(evidence.text)
            if heading:
                blocks.append(f"**{heading}**\n{body} [{evidence.doc_id}]")
            else:
                blocks.append(f"{body} [{evidence.doc_id}]")
        latest = max(evidence.retrieved_at for evidence in citations)
        return (
            "根据校园知识库中的官方资料：\n\n"
            + "\n\n".join(blocks)
            + f"\n\n> 内容来自公开资料快照（最近抓取日期 {latest.isoformat()}），具体以学校官网最新通知为准。"
        )

    def _local_chat_answer(self, query: str) -> str:
        text = query.strip().lower()
        if re.search(r"^(你好|您好|hi|hello|嗨|哈喽|在吗|早上好|下午好|晚上好)", text):
            return (
                "你好！我是 **ChatSEU 校园智能助手**。\n\n"
                "我可以帮你查询图书馆开放时间、借阅规则、成绩复核流程，也可以调用演示工具查询成绩、课表和空教室。"
                "试试问我：\n\n"
                "- 图书馆几点关门？\n"
                "- 查一下我 2026-fall 的成绩\n"
                "- 我想看第 1 周的课表"
            )
        if re.search(r"你是谁|你叫什么|自我介绍|你能做什么|你会什么|怎么用", text):
            return (
                "我是 **ChatSEU 校园智能助手**（当前为本地演示模式）。\n\n"
                "我的工作方式是：先用规则路由判断问题该走**知识库检索**还是**校园工具**，"
                "再基于检索到的官方资料快照或工具返回结果作答，并展示引用和工具调用轨迹。\n\n"
                "配置 `DEEPSEEK_API_KEY` 后，我会切换到大模型生成模式，回答会更自然、更开放。"
            )
        if re.search(r"谢谢|感谢|多谢|辛苦", text):
            return "不客气～还有校园相关问题随时问我。"
        return (
            "这个问题暂时超出了我的校园知识库范围，我不想凭空猜测。\n\n"
            "我目前可以回答这些方向：\n\n"
            "- **图书馆**：开放时间、借阅期限、续借与预约规则\n"
            "- **教务**：校历与上课时间、成绩复核流程\n"
            "- **校区**：无锡校区公共教室开放安排\n"
            "- **演示工具**：成绩、课表、空教室、指定日期日程查询（合成数据）\n\n"
            "你可以换个更具体的问法，或者配置 `DEEPSEEK_API_KEY` 启用 DeepSeek 大模型回答。"
        )

    def _token_events(self, text: str) -> Iterator[Event]:
        delay = max(0.0, self.config.stream_delay)
        chunk_size = 6
        for start in range(0, len(text), chunk_size):
            yield {"type": "token", "text": text[start : start + chunk_size]}
            if delay:
                time.sleep(delay)

    def _local_events(
        self,
        query: str,
        history: list[dict[str, str]],
        route: RouteDecision,
        *,
        preloaded_citations: list[Evidence] | None = None,
        emit_citations: bool = True,
    ) -> Iterator[Event]:
        citations = (
            preloaded_citations
            if preloaded_citations is not None
            else (self.select_evidence(query) if route.use_rag else [])
        )
        citation_payloads = [self._citation_payload(evidence) for evidence in citations]
        if emit_citations:
            for payload in citation_payloads:
                yield {"type": "citation", **payload}

        answer_parts: list[str] = []
        tool_trace: list[dict[str, Any]] = []
        if route.tools:
            tool_answers, tool_events = self._local_tool_answers(query, route)
            tool_trace = list(tool_events)
            for event in tool_events:
                yield event
            answer_parts.extend(tool_answers)
        if citations:
            answer_parts.append(self._local_rag_answer(citations))
        elif route.use_rag and not route.tools:
            answer_parts.append(
                "我在校园知识库中没有找到与该问题直接相关的官方资料，为了避免误导就不做猜测了。\n\n"
                "建议换一个更具体的问法，或咨询学校相关部门的官方通知。"
            )
        if not route.tools and not route.use_rag:
            answer_parts.append(self._local_chat_answer(query))

        answer = "\n\n".join(part for part in answer_parts if part).strip()
        if not answer:
            answer = "抱歉，我暂时无法回答这个问题，请换一种问法再试一次。"
        yield from self._token_events(answer)
        yield {
            "type": "done",
            "answer": answer,
            "status": "ok",
            "mode": "local",
            "model": self.model_name,
            "route": route.intent,
            "route_label": route.label,
            "citations": citation_payloads,
            "tool_trace": tool_trace,
        }

    # -------------------------------------------------------------- Public

    def stream_events(
        self, message: str, history: list[dict[str, str]] | None = None
    ) -> Iterator[Event]:
        """Stream one bounded answer as typed events."""

        query = message.strip()
        if not query:
            raise ValueError("message must not be blank")
        route = route_query(query)
        cleaned_history = _clean_history(history)
        meta: Event = {
            "type": "meta",
            "mode": self.mode,
            "model": self.model_name,
            "route": route.intent,
            "route_label": route.label,
            "tools": list(route.tools),
            "reason": route.reason,
        }
        yield meta
        if self.mode == "deepseek":
            yield from self._deepseek_events(query, cleaned_history, route, meta)
            return
        yield from self._local_events(query, cleaned_history, route)

    def complete(
        self, message: str, history: list[dict[str, str]] | None = None
    ) -> dict[str, Any]:
        """Collect the streamed events into one JSON-friendly response."""

        meta: Event = {}
        citations: list[Event] = []
        tool_trace: list[Event] = []
        notices: list[str] = []
        done: Event | None = None
        for event in self.stream_events(message, history):
            event_type = event.get("type")
            if event_type == "meta":
                meta = event
            elif event_type == "citation":
                citations.append(event)
            elif event_type == "tool":
                tool_trace.append(event)
            elif event_type == "notice":
                notices.append(str(event.get("message", "")))
            elif event_type == "done":
                done = event
        if done is None:
            raise RuntimeError("agent stream ended without a done event")
        return {
            "answer": done["answer"],
            "status": done["status"],
            "mode": meta.get("mode", self.mode),
            "model": meta.get("model", self.model_name),
            "route": meta.get("route", "chat"),
            "route_label": meta.get("route_label", ROUTE_LABELS["chat"]),
            "reason": meta.get("reason", ""),
            "citations": citations,
            "tool_trace": tool_trace,
            "notices": notices,
        }
