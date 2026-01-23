from __future__ import annotations

import argparse
import json
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class Preset:
    name: str
    url: str


PRESETS: dict[str, Preset] = {
    "alpaca_en": Preset(
        name="alpaca_en",
        url="https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json",
    ),
    "alpaca_zh": Preset(
        name="alpaca_zh",
        url="https://raw.githubusercontent.com/ymcui/Chinese-LLaMA-Alpaca/main/data/alpaca_data_zh_51k.json",
    ),
    "alpaca_gpt4_zh": Preset(
        name="alpaca_gpt4_zh",
        url="https://raw.githubusercontent.com/Instruction-Tuning-with-GPT-4/GPT-4-LLM/main/data/alpaca_gpt4_data_zh.json",
    ),
}


def _get_str(obj: Any) -> str | None:
    if obj is None:
        return None
    if isinstance(obj, str):
        s = obj.strip()
        return s if s else None
    return None


def _to_messages(record: dict[str, Any], *, system: str | None) -> dict[str, Any] | None:
    instruction = _get_str(record.get("instruction"))
    output = _get_str(record.get("output"))
    if instruction is None or output is None:
        return None
    inp = _get_str(record.get("input"))
    user = instruction if not inp else f"{instruction}\n\n{inp}"

    msgs: list[dict[str, str]] = []
    if system is not None and system.strip():
        msgs.append({"role": "system", "content": system.strip()})
    msgs.append({"role": "user", "content": user})
    msgs.append({"role": "assistant", "content": output})
    return {"messages": msgs}


def _sanitize_filename(s: str) -> str:
    keep: list[str] = []
    for ch in s:
        if ch.isalnum() or ch in ("-", "_", "."):
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip("_")


def _download_json(url: str, *, timeout_s: int) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "minillm/0.1 (+https://github.com)",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        raw = r.read()
    return json.loads(raw)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Download public instruction datasets (via URL) and convert to messages JSONL.")
    parser.add_argument("--preset", type=str, choices=sorted(PRESETS.keys()), default="alpaca_zh")
    parser.add_argument("--url", type=str, default=None, help="Override preset URL")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--limit", type=int, default=20000)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument(
        "--system",
        type=str,
        default="你是一个有帮助的中文助手。",
        help="System prompt (set to empty string to disable)",
    )
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    url = args.url or preset.url

    obj = _download_json(url, timeout_s=args.timeout)
    if not isinstance(obj, list):
        raise ValueError(f"Expected a JSON list, got: {type(obj).__name__}")

    records: list[dict[str, Any]] = [r for r in obj if isinstance(r, dict)]
    if args.shuffle:
        rng = random.Random(args.seed)
        rng.shuffle(records)
    if args.limit is not None and args.limit > 0:
        records = records[: args.limit]

    system = args.system if args.system else None

    out_path = (
        Path(args.out)
        if args.out is not None
        else Path("data")
        / "downloads"
        / f"{_sanitize_filename(args.preset)}_n{len(records)}.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    skipped = 0
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            ex = _to_messages(r, system=system)
            if ex is None:
                skipped += 1
                continue
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
            kept += 1

    print(f"Downloaded: {url}")
    print(f"Kept: {kept}  Skipped: {skipped}")
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    _main()
