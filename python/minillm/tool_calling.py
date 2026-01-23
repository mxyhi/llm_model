from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from .mcp_tools import McpToolRunner, McpToolSpec
from .types import ChatMessage


TOOL_CALL_START = "<tool_call>"
TOOL_CALL_END = "</tool_call>"


@dataclass(frozen=True, slots=True)
class ToolCall:
    server: str
    name: str
    arguments: dict[str, Any]


def render_tools_prompt(tools: Sequence[McpToolSpec], *, max_chars: int) -> str:
    # Keep it ASCII-heavy because byte-level tokenizers may have tiny context.
    lines: list[str] = []
    lines.append("You can call MCP tools to get real-world info.")
    lines.append("If a tool can answer, DO NOT guess. Call the tool.")
    lines.append("To call a tool, output ONLY ONE line:")
    lines.append(f"{TOOL_CALL_START}{{\"server\":\"...\",\"name\":\"...\",\"arguments\":{{...}}}}{TOOL_CALL_END}")
    lines.append("After calling, you will get a system <tool_result ...>...</tool_result>. Use it to answer.")
    lines.append("Available tools:")

    for t in tools:
        desc = (t.description or "").replace("\n", " ").strip()
        if len(desc) > 80:
            desc = desc[:77] + "..."
        schema_hint = ""
        props = t.input_schema.get("properties")
        if isinstance(props, dict) and props:
            keys = list(props.keys())[:8]
            schema_hint = f" args={','.join(keys)}"
        lines.append(f"- {t.server}.{t.name}: {desc}{schema_hint}")

    out = "\n".join(lines).strip() + "\n"
    if max_chars > 0 and len(out) > max_chars:
        return out[: max_chars - 1] + "\n"
    return out


def _find_last_user_content(messages: Sequence[ChatMessage]) -> str | None:
    for m in reversed(messages):
        if m.role == "user":
            return m.content
    return None


def _looks_like_current_time_question(text: str) -> bool:
    s = text.strip().lower()
    if not s:
        return False

    # Avoid false positives.
    if "时间复杂度" in text or "time complexity" in s:
        return False

    patterns = [
        r"\bwhat\s+time\b",
        r"\bwhat\s+time\s+is\s+it\b",
        r"\bcurrent\s+time\b",
        r"\btime\s+now\b",
    ]
    if any(re.search(p, s) for p in patterns):
        return True

    zh_hits = ["现在几点", "几点了", "当前时间", "现在时间", "现在的时间", "时间是几点", "北京时间"]
    return any(k in text for k in zh_hits)


def _find_time_tool(tools: Sequence[McpToolSpec]) -> McpToolSpec | None:
    # Prefer the built-in time tool if available.
    for t in tools:
        if t.server == "builtin_time" and t.name == "time_now":
            return t
    for t in tools:
        if t.name == "time_now":
            return t
    return None


def try_parse_tool_call(text: str) -> ToolCall | None:
    start = text.find(TOOL_CALL_START)
    if start == -1:
        return None
    end = text.find(TOOL_CALL_END, start + len(TOOL_CALL_START))
    if end == -1:
        return None
    payload = text[start + len(TOOL_CALL_START) : end].strip()
    if not payload:
        return None

    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None

    server = obj.get("server")
    name = obj.get("name")
    arguments = obj.get("arguments", {})

    if not isinstance(server, str) or not server:
        return None
    if not isinstance(name, str) or not name:
        return None
    if not isinstance(arguments, dict):
        return None
    return ToolCall(server=server, name=name, arguments=arguments)


async def chat_with_mcp_tools(
    *,
    mcp: McpToolRunner,
    messages: list[ChatMessage],
    generate_once: Callable[[list[ChatMessage]], str],
    max_tool_turns: int = 4,
    tools_prompt_max_chars: int = 2000,
    tool_result_max_chars: int = 8000,
) -> str:
    tools = await mcp.list_tools()
    tools_prompt = render_tools_prompt(tools, max_chars=tools_prompt_max_chars)

    # Insert tool prompt right before the last user message if possible, so the user query remains last.
    injected: list[ChatMessage] = []
    last_user_idx = None
    for i, m in enumerate(messages):
        if m.role == "user":
            last_user_idx = i

    if last_user_idx is None:
        injected = [*messages, ChatMessage(role="system", content=tools_prompt)]
    else:
        injected = [
            *messages[:last_user_idx],
            ChatMessage(role="system", content=tools_prompt),
            *messages[last_user_idx:],
        ]

    history: list[ChatMessage] = injected

    # Auto-call built-in time tool for "current time" queries.
    # This makes tool calling reliable for small models.
    last_user = _find_last_user_content(messages)
    time_tool = _find_time_tool(tools)
    if last_user is not None and time_tool is not None and _looks_like_current_time_question(last_user):
        call = ToolCall(server=time_tool.server, name=time_tool.name, arguments={})
        history.append(
            ChatMessage(
                role="assistant",
                content=f"{TOOL_CALL_START}{json.dumps({'server': call.server, 'name': call.name, 'arguments': call.arguments}, ensure_ascii=False)}{TOOL_CALL_END}",
            )
        )
        try:
            tool_text = await mcp.call_tool(server=call.server, name=call.name, arguments=call.arguments)
        except Exception as e:  # pragma: no cover
            tool_text = f"[TOOL_CALL_FAILED] {type(e).__name__}: {e}"
        if tool_result_max_chars > 0 and len(tool_text) > tool_result_max_chars:
            tool_text = tool_text[: tool_result_max_chars - 1] + "\n"
        history.append(
            ChatMessage(
                role="system",
                content=(
                    f"<tool_result server=\"{call.server}\" name=\"{call.name}\">\n"
                    f"{tool_text}\n"
                    "</tool_result>"
                ),
            )
        )

    for _ in range(max_tool_turns):
        assistant_text = await asyncio.to_thread(generate_once, history)
        call = try_parse_tool_call(assistant_text)
        if call is None:
            return assistant_text

        # Keep the tool call in the conversation (so the model can "see" what it requested),
        # but do not expose it as final output.
        history.append(
            ChatMessage(
                role="assistant",
                content=f"{TOOL_CALL_START}{json.dumps({'server': call.server, 'name': call.name, 'arguments': call.arguments}, ensure_ascii=False)}{TOOL_CALL_END}",
            )
        )

        try:
            tool_text = await mcp.call_tool(server=call.server, name=call.name, arguments=call.arguments)
        except Exception as e:  # pragma: no cover
            tool_text = f"[TOOL_CALL_FAILED] {type(e).__name__}: {e}"

        if tool_result_max_chars > 0 and len(tool_text) > tool_result_max_chars:
            tool_text = tool_text[: tool_result_max_chars - 1] + "\n"

        history.append(
            ChatMessage(
                role="system",
                content=(
                    f"<tool_result server=\"{call.server}\" name=\"{call.name}\">\n"
                    f"{tool_text}\n"
                    "</tool_result>"
                ),
            )
        )

    # One final attempt (no more tool calls allowed).
    assistant_text = await asyncio.to_thread(generate_once, history)
    if try_parse_tool_call(assistant_text) is None:
        return assistant_text
    return "[TOOL_CALL_LIMIT_REACHED]"
