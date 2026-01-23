from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .types import ChatExample, ChatMessage


def _map_role(role: str) -> str | None:
    r = role.strip().lower()
    if r in ("system", "developer"):
        return "system"
    if r in ("user", "human"):
        return "user"
    if r in ("assistant", "gpt", "bot"):
        return "assistant"
    return None


def _get_str(obj: Any) -> str | None:
    if obj is None:
        return None
    if isinstance(obj, str):
        s = obj.strip()
        return s if s else None
    return None


def _from_messages_field(rec: dict[str, Any], *, system: str | None) -> ChatExample | None:
    msgs_obj = rec.get("messages")
    if not isinstance(msgs_obj, list) or not msgs_obj:
        return None

    out: list[ChatMessage] = []
    for m in msgs_obj:
        if not isinstance(m, dict):
            return None
        role_raw = _get_str(m.get("role")) or _get_str(m.get("from"))
        content = _get_str(m.get("content")) or _get_str(m.get("value")) or _get_str(m.get("text"))
        if role_raw is None or content is None:
            return None
        role = _map_role(role_raw)
        if role is None:
            return None
        out.append(ChatMessage(role=role, content=content))

    if system is not None and system.strip():
        if out[0].role != "system":
            out.insert(0, ChatMessage(role="system", content=system.strip()))

    if out[-1].role != "assistant":
        return None
    return ChatExample(messages=tuple(out))


def _from_conversations_field(rec: dict[str, Any], *, system: str | None) -> ChatExample | None:
    conv_obj = rec.get("conversations")
    if not isinstance(conv_obj, list) or not conv_obj:
        return None

    out: list[ChatMessage] = []
    for m in conv_obj:
        if not isinstance(m, dict):
            return None
        role_raw = _get_str(m.get("role")) or _get_str(m.get("from"))
        content = _get_str(m.get("content")) or _get_str(m.get("value"))
        if role_raw is None or content is None:
            return None
        role = _map_role(role_raw)
        if role is None:
            return None
        out.append(ChatMessage(role=role, content=content))

    if system is not None and system.strip():
        if out[0].role != "system":
            out.insert(0, ChatMessage(role="system", content=system.strip()))

    if out[-1].role != "assistant":
        return None
    return ChatExample(messages=tuple(out))


def _from_alpaca_style(rec: dict[str, Any], *, system: str | None) -> ChatExample | None:
    instruction = _get_str(rec.get("instruction"))
    output = _get_str(rec.get("output")) or _get_str(rec.get("response"))
    if instruction is None or output is None:
        return None
    inp = _get_str(rec.get("input"))

    user = instruction if not inp else f"{instruction}\n\n{inp}"

    msgs: list[ChatMessage] = []
    if system is not None and system.strip():
        msgs.append(ChatMessage(role="system", content=system.strip()))
    msgs.append(ChatMessage(role="user", content=user))
    msgs.append(ChatMessage(role="assistant", content=output))
    return ChatExample(messages=tuple(msgs))


def _from_prompt_completion(rec: dict[str, Any], *, system: str | None) -> ChatExample | None:
    prompt = _get_str(rec.get("prompt"))
    completion = _get_str(rec.get("completion"))
    if prompt is None or completion is None:
        return None
    msgs: list[ChatMessage] = []
    if system is not None and system.strip():
        msgs.append(ChatMessage(role="system", content=system.strip()))
    msgs.append(ChatMessage(role="user", content=prompt))
    msgs.append(ChatMessage(role="assistant", content=completion))
    return ChatExample(messages=tuple(msgs))


def record_to_example(rec: dict[str, Any], *, system: str | None) -> ChatExample | None:
    # Priority: explicit chat fields
    ex = _from_messages_field(rec, system=system)
    if ex is not None:
        return ex
    ex = _from_conversations_field(rec, system=system)
    if ex is not None:
        return ex

    # Then: instruct/pair fields
    ex = _from_alpaca_style(rec, system=system)
    if ex is not None:
        return ex
    ex = _from_prompt_completion(rec, system=system)
    if ex is not None:
        return ex
    return None


def _sanitize_filename(s: str) -> str:
    keep: list[str] = []
    for ch in s:
        if ch.isalnum() or ch in ("-", "_", "."):
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip("_")


def _main() -> None:
    parser = argparse.ArgumentParser(description="Download a public Hugging Face dataset and convert to messages JSONL.")
    parser.add_argument("--dataset", type=str, default="shibing624/alpaca-zh", help="HF dataset repo id")
    parser.add_argument("--config", type=str, default=None, help="Optional dataset config name")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output JSONL path (default: data/downloads/<dataset>_<split>.jsonl)",
    )
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--system",
        type=str,
        default="你是一个有帮助的助手。",
        help="System prompt (set to empty string to disable)",
    )
    args = parser.parse_args()

    try:
        from datasets import load_dataset  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Missing dependency 'datasets'. Install it with: pip install datasets\n"  # noqa: EM101
            "(or: pip install -r python/requirements.txt)"
        ) from e

    ds = load_dataset(args.dataset, args.config, split=args.split)
    if args.shuffle:
        ds = ds.shuffle(seed=args.seed)
    if args.limit is not None and args.limit > 0:
        ds = ds.select(range(min(args.limit, len(ds))))

    system = args.system if args.system else None

    out_path = (
        Path(args.out)
        if args.out is not None
        else Path("data")
        / "downloads"
        / (
            f"{_sanitize_filename(args.dataset)}_"
            f"{_sanitize_filename(args.split)}"
            f"_n{args.limit if args.limit is not None else 'all'}.jsonl"
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    skipped = 0

    with out_path.open("w", encoding="utf-8") as f:
        for rec in ds:
            if not isinstance(rec, dict):
                skipped += 1
                continue
            ex = record_to_example(rec, system=system)
            if ex is None:
                skipped += 1
                continue
            obj = {
                "messages": [{"role": m.role, "content": m.content} for m in ex.messages],
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            kept += 1

    print(f"Downloaded: {args.dataset} split={args.split}")
    print(f"Kept: {kept}  Skipped: {skipped}")
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    _main()
