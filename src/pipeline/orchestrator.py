"""End-to-end Layer 1 -> Layer 2 -> Layer 3 pipeline orchestrator."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
import json
import os
import re
from typing import Any, Literal
import uuid

import jsonschema

from pipeline.layer_2 import run_layer_2
from pipeline.llm_client import VLLMClient
from pipeline.schemas import (
    FINANCIAL_NLU_SCHEMA,
    LAYER1_SYSTEM_PROMPT,
    LAYER3_SYSTEM_PROMPT,
)

NLU_MODEL_NAME = os.getenv("VLLM_NLU_MODEL", "nlu_parser")
GUIDE_MODEL_NAME = os.getenv("VLLM_GUIDE_MODEL", "guide")

SessionStatus = Literal["collecting_info", "ready_for_guide", "completed"]


@dataclass
class SessionState:
    """In-memory conversation and simulation state for one user session."""

    session_id: str
    messages: list[dict[str, str]] = field(default_factory=list)
    status: SessionStatus = "collecting_info"
    layer1_json: dict[str, Any] | None = None
    layer2_json: dict[str, Any] | None = None
    layer3_markdown: str | None = None


_SECTION3_HEADING_RE = re.compile(r"^\s*(?:#{1,6}\s*|\*\*)3\.", re.MULTILINE)
_NEXT_SECTION_HEADING_RE = re.compile(r"^\s*(?:#{1,6}\s*|\*\*)[4-9]\.", re.MULTILINE)
_MARKDOWN_TABLE_BLOCK_RE = re.compile(r"(?:^[ \t]*\|.*(?:\r?\n|$)){2,}", re.MULTILINE)


def _format_vnd(amount: int | float) -> str:
    """Format an integer/float VND amount with dot thousands separators."""
    return f"{round(amount):,}".replace(",", ".")


def _format_pct(value: int | float) -> str:
    """Format a ratio (e.g. 0.32) as a Vietnamese comma-decimal percentage (e.g. '32,0%')."""
    return f"{float(value) * 100:.1f}%".replace(".", ",")


def _format_decimal_vi(value: int | float, decimals: int = 2) -> str:
    """Format a decimal number using a Vietnamese comma separator."""
    return f"{float(value):.{decimals}f}".replace(".", ",")


def _strip_extra_fields(data: Any, schema: dict[str, Any]) -> Any:
    """Recursively drop keys not declared in schema['properties'] to avoid additionalProperties errors."""
    if not isinstance(schema, dict):
        return data
    if isinstance(data, list) and isinstance(schema.get("items"), dict):
        return [_strip_extra_fields(item, schema["items"]) for item in data]
    if isinstance(data, dict) and isinstance(schema.get("properties"), dict):
        props = schema["properties"]
        return {k: _strip_extra_fields(v, props[k]) for k, v in data.items() if k in props}
    return data


def render_timeline_markdown(timeline: list[dict[str, Any]]) -> str:
    """Render a deterministic 12-month, 13-column Markdown table from Layer 2 timeline data."""
    if not timeline:
        return ""

    headers = [
        "Tháng",
        "Thu nhập ròng",
        "Chi cố định (có lạm phát)",
        "Chi biến đổi",
        "Nợ hiện tại",
        "Trả góp mới",
        "Chi đột xuất",
        "Dòng tiền ròng",
        "Tỷ lệ tiết kiệm",
        "Dự phòng đầu kỳ",
        "Dự phòng cuối kỳ",
        "DTI",
        "Runway (tháng)",
    ]
    alignments = ["---"] + ["---:"] * (len(headers) - 1)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    for row in timeline:
        cells = [
            str(row["month"]),
            _format_vnd(row["income"]),
            _format_vnd(row["fixed_cost_inflated"]),
            _format_vnd(row["variable_cost_inflated"]),
            _format_vnd(row["existing_debt"]),
            _format_vnd(row["new_installment"]),
            _format_vnd(row["one_off_outflow"]),
            _format_vnd(row["net_cashflow"]),
            _format_pct(row["savings_rate"]),
            _format_vnd(row["opening_reserve"]),
            _format_vnd(row["closing_reserve"]),
            _format_pct(row["dti"]),
            _format_decimal_vi(row["emergency_fund_coverage_months"], 2),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _replace_section3_table(markdown: str, timeline: list[dict[str, Any]]) -> str:
    """Replace the LLM-generated table in section 3 with the deterministic Layer 2 table."""
    table_md = render_timeline_markdown(timeline)
    if not table_md:
        return markdown

    sec3_match = _SECTION3_HEADING_RE.search(markdown)
    if not sec3_match:
        return markdown

    sec3_body_start = markdown.find("\n", sec3_match.start())
    if sec3_body_start == -1:
        return f"{markdown}\n\n{table_md}"

    next_sec_match = _NEXT_SECTION_HEADING_RE.search(markdown, pos=sec3_body_start + 1)
    sec3_end = next_sec_match.start() if next_sec_match else len(markdown)
    sec3_slice = markdown[sec3_body_start:sec3_end]

    table_match = _MARKDOWN_TABLE_BLOCK_RE.search(sec3_slice)
    if table_match:
        replacement = table_md + ("\n" if table_match.group(0).endswith("\n") else "")
        updated_slice = (
            sec3_slice[: table_match.start()] + replacement + sec3_slice[table_match.end() :]
        )
    else:
        updated_slice = sec3_slice.rstrip("\n") + f"\n\n{table_md}\n"

    return markdown[:sec3_body_start] + updated_slice + markdown[sec3_end:]


class FinancePipelineOrchestrator:
    """Coordinates Layer 1 NLU chat, Layer 2 simulation, and Layer 3 coaching."""

    def __init__(self, llm_client: VLLMClient | None = None) -> None:
        self.llm = llm_client or VLLMClient()
        self.sessions: dict[str, SessionState] = {}

    def get_session(self, session_id: str) -> SessionState:
        """Retrieve an existing session or raise KeyError."""
        if session_id not in self.sessions:
            raise KeyError(f"Session '{session_id}' not found")
        return self.sessions[session_id]

    async def start_session(
        self,
        *,
        user_context: dict[str, Any],
        initial_message: str,
    ) -> tuple[SessionState, str]:
        """Create a session with user context + initial prompt and run the first Layer 1 turn."""
        session_id = uuid.uuid4().hex
        initial_prompt = (
            f"{json.dumps(user_context, ensure_ascii=False, indent=2)}\n"
            f"{initial_message.strip()}"
        )
        session = SessionState(
            session_id=session_id,
            messages=[
                {"role": "system", "content": LAYER1_SYSTEM_PROMPT},
                {"role": "user", "content": initial_prompt},
            ],
        )
        self.sessions[session_id] = session
        reply = await self._run_layer1_turn(session)
        return session, reply

    async def send_message(self, session_id: str, user_message: str) -> tuple[SessionState, str]:
        """Append a user follow-up message and advance Layer 1 (and Layer 2 if complete)."""
        session = self.get_session(session_id)
        if session.status != "collecting_info":
            raise ValueError(f"Session '{session_id}' already completed Layer 1")

        session.messages.append({"role": "user", "content": user_message.strip()})
        reply = await self._run_layer1_turn(session)
        return session, reply

    async def _run_layer1_turn(self, session: SessionState) -> str:
        """Call Layer 1 NLU model, validate JSON if emitted, and run Layer 2 when ready."""
        reply = await self.llm.chat_completion(
            model=NLU_MODEL_NAME,
            messages=session.messages,
            max_tokens=4096,
            temperature=0.1,
            top_p=0.5,
            repetition_penalty=1.05,
        )

        parsed = self._try_parse_json(reply)
        needs_schema_fallback = False

        if isinstance(parsed, dict):
            parsed = _strip_extra_fields(parsed, FINANCIAL_NLU_SCHEMA)
            try:
                jsonschema.validate(instance=parsed, schema=FINANCIAL_NLU_SCHEMA)
            except jsonschema.ValidationError:
                needs_schema_fallback = True
        elif self._looks_like_json_output(reply):
            needs_schema_fallback = True

        if needs_schema_fallback:
            # Re-generate final turn using vLLM schema-constrained decoding
            reply = await self.llm.chat_completion(
                model=NLU_MODEL_NAME,
                messages=session.messages,
                max_tokens=4096,
                temperature=0.0,
                top_p=1.0,
                repetition_penalty=1.0,
                json_schema=FINANCIAL_NLU_SCHEMA,
            )
            parsed = self._try_parse_json(reply)
            if not isinstance(parsed, dict):
                parsed = json.loads(reply)
            parsed = _strip_extra_fields(parsed, FINANCIAL_NLU_SCHEMA)
            jsonschema.validate(instance=parsed, schema=FINANCIAL_NLU_SCHEMA)

        if isinstance(parsed, dict):
            session.messages.append({"role": "assistant", "content": reply})
            session.layer1_json = parsed
            session.layer2_json = run_layer_2(parsed)
            session.status = "ready_for_guide"
            return reply

        session.messages.append({"role": "assistant", "content": reply})
        return reply

    def _build_layer3_messages(self, session: SessionState) -> list[dict[str, str]]:
        if session.layer2_json is None:
            raise ValueError(f"Session '{session.session_id}' has no Layer 2 output yet")
        return [
            {"role": "system", "content": LAYER3_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(session.layer2_json, ensure_ascii=False)},
        ]

    async def generate_guide(self, session_id: str) -> SessionState:
        """Run Layer 3 synchronously (non-streaming) and store the Markdown report."""
        session = self.get_session(session_id)
        if session.layer3_markdown is not None:
            return session

        markdown = await self.llm.chat_completion(
            model=GUIDE_MODEL_NAME,
            messages=self._build_layer3_messages(session),
            max_tokens=5120,
            temperature=0.1,
            top_p=0.5,
            repetition_penalty=1.05,
        )
        timeline = (session.layer2_json or {}).get("timeline", [])
        session.layer3_markdown = _replace_section3_table(markdown, timeline)
        session.status = "completed"
        return session

    async def stream_guide(self, session_id: str) -> AsyncIterator[str]:
        """Stream Layer 3 Markdown tokens and persist the final report on completion."""
        session = self.get_session(session_id)
        if session.layer3_markdown is not None:
            yield session.layer3_markdown
            return

        timeline = (session.layer2_json or {}).get("timeline", [])
        table_md = render_timeline_markdown(timeline)

        emitted_chunks: list[str] = []
        line_buf = ""
        in_section_3 = False
        in_table = False
        table_emitted = False

        async for token in self.llm.stream_chat_completion(
            model=GUIDE_MODEL_NAME,
            messages=self._build_layer3_messages(session),
            max_tokens=5120,
            temperature=0.1,
            top_p=0.5,
            repetition_penalty=1.05,
        ):
            if not table_md:
                emitted_chunks.append(token)
                yield token
                continue

            line_buf += token
            while "\n" in line_buf:
                line, line_buf = line_buf.split("\n", 1)
                line_with_nl = line + "\n"

                if _SECTION3_HEADING_RE.match(line):
                    in_section_3 = True
                    emitted_chunks.append(line_with_nl)
                    yield line_with_nl
                    continue

                if in_section_3 and _NEXT_SECTION_HEADING_RE.match(line):
                    if not table_emitted:
                        out = table_md + "\n"
                        emitted_chunks.append(out)
                        yield out
                        table_emitted = True
                    in_table = False
                    in_section_3 = False
                    emitted_chunks.append(line_with_nl)
                    yield line_with_nl
                    continue

                if in_section_3 and not table_emitted and line.lstrip().startswith("|"):
                    in_table = True
                    continue

                if in_table:
                    if not table_emitted:
                        out = table_md + "\n"
                        emitted_chunks.append(out)
                        yield out
                        table_emitted = True
                    in_table = False

                emitted_chunks.append(line_with_nl)
                yield line_with_nl

        if table_md and line_buf:
            if in_section_3 and not table_emitted and line_buf.lstrip().startswith("|"):
                emitted_chunks.append(table_md)
                yield table_md
                table_emitted = True
            else:
                if in_table and not table_emitted:
                    out = table_md + "\n"
                    emitted_chunks.append(out)
                    yield out
                    table_emitted = True
                emitted_chunks.append(line_buf)
                yield line_buf
        elif table_md and in_table and not table_emitted:
            emitted_chunks.append(table_md)
            yield table_md
            table_emitted = True

        session.layer3_markdown = "".join(emitted_chunks).strip()
        session.status = "completed"

    @staticmethod
    def _try_parse_json(text: str) -> Any:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _looks_like_json_output(text: str) -> bool:
        """Detect an attempted Layer 1 JSON response even when JSON syntax is invalid."""
        stripped = text.strip()
        if stripped.startswith("{") or stripped.startswith("```json"):
            return True
        return '"user_intent"' in stripped and '"baseline_cashflow"' in stripped
