from __future__ import annotations

import json
from pathlib import Path
from typing import cast
from typing import Iterable

from .types import ChatMessage, PreferenceExample, Role


def _parse_role(obj: object) -> Role:
    if obj in ("system", "user", "assistant"):
        return cast(Role, obj)
    raise ValueError(f"invalid role: {obj!r}")


def _parse_message(obj: object) -> ChatMessage:
    if not isinstance(obj, dict):
        raise ValueError(f"message must be object, got: {type(obj).__name__}")
    role_obj = obj.get("role")
    content_obj = obj.get("content")
    role = _parse_role(role_obj)
    if not isinstance(content_obj, str):
        raise ValueError("message.content must be string")
    return ChatMessage(role=role, content=content_obj)


def _parse_example(obj: object) -> PreferenceExample:
    if not isinstance(obj, dict):
        raise ValueError("each line must be a JSON object")

    prompt_obj = obj.get("prompt")
    if not isinstance(prompt_obj, list):
        raise ValueError("example.prompt must be a list")

    chosen_obj = obj.get("chosen")
    rejected_obj = obj.get("rejected")
    if not isinstance(chosen_obj, str):
        raise ValueError("example.chosen must be a string")
    if not isinstance(rejected_obj, str):
        raise ValueError("example.rejected must be a string")

    prompt = tuple(_parse_message(m) for m in prompt_obj)
    if len(prompt) == 0:
        raise ValueError("example.prompt must not be empty")

    return PreferenceExample(prompt=prompt, chosen=chosen_obj, rejected=rejected_obj)


def read_preference_jsonl(path: str | Path) -> list[PreferenceExample]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))

    examples: list[PreferenceExample] = []
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                examples.append(_parse_example(obj))
            except Exception as e:  # noqa: BLE001 - 教学代码：保留上下文
                raise ValueError(f"invalid preference jsonl at line {line_no}: {e}") from e
    return examples


def write_preference_jsonl(path: str | Path, examples: Iterable[PreferenceExample]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for ex in examples:
            obj = {
                "prompt": [{"role": m.role, "content": m.content} for m in ex.prompt],
                "chosen": ex.chosen,
                "rejected": ex.rejected,
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
