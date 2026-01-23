from __future__ import annotations

import argparse
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

from .data import read_jsonl, write_jsonl
from .types import ChatExample


def _canonical_text(ex: ChatExample) -> str:
    parts: list[str] = []
    for m in ex.messages:
        content = " ".join(m.content.strip().split())
        parts.append(f"{m.role}:{content}")
    return "\n".join(parts)


def _fingerprint(ex: ChatExample) -> str:
    s = _canonical_text(ex)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def _total_chars(ex: ChatExample) -> int:
    return sum(len(m.content) for m in ex.messages)


def _assistant_chars(ex: ChatExample) -> int:
    last = ex.messages[-1]
    return len(last.content) if last.role == "assistant" else 0


@dataclass(frozen=True, slots=True)
class CurateStats:
    total_in: int
    kept: int
    filtered: int
    deduped: int


def curate_chat_examples(
    examples: list[ChatExample],
    *,
    min_total_chars: int,
    max_total_chars: int,
    min_assistant_chars: int,
    dedup: bool,
    seed: int,
    max_examples: int | None,
) -> tuple[list[ChatExample], CurateStats]:
    kept: list[ChatExample] = []
    seen: set[str] = set()

    filtered = 0
    deduped = 0

    for ex in examples:
        tc = _total_chars(ex)
        ac = _assistant_chars(ex)
        if tc < min_total_chars or tc > max_total_chars or ac < min_assistant_chars:
            filtered += 1
            continue

        if dedup:
            fp = _fingerprint(ex)
            if fp in seen:
                deduped += 1
                continue
            seen.add(fp)

        kept.append(ex)

    if max_examples is not None and len(kept) > max_examples:
        rng = random.Random(seed)
        rng.shuffle(kept)
        kept = kept[:max_examples]

    return (
        kept,
        CurateStats(
            total_in=len(examples),
            kept=len(kept),
            filtered=filtered,
            deduped=deduped,
        ),
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description="Curate (filter + dedup) a chat JSONL dataset.")
    parser.add_argument(
        "--in",
        dest="inputs",
        action="append",
        required=True,
        help="Input JSONL path (repeatable).",
    )
    parser.add_argument("--out", type=str, required=True, help="Output JSONL path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-examples", type=int, default=None)

    parser.add_argument("--min-total-chars", type=int, default=1)
    parser.add_argument("--max-total-chars", type=int, default=20000)
    parser.add_argument("--min-assistant-chars", type=int, default=1)
    parser.add_argument("--dedup", action="store_true", help="Enable exact dedup by normalized text")

    args = parser.parse_args()

    all_examples: list[ChatExample] = []
    for p in args.inputs:
        all_examples.extend(read_jsonl(Path(p)))

    curated, stats = curate_chat_examples(
        all_examples,
        min_total_chars=args.min_total_chars,
        max_total_chars=args.max_total_chars,
        min_assistant_chars=args.min_assistant_chars,
        dedup=args.dedup,
        seed=args.seed,
        max_examples=args.max_examples,
    )

    write_jsonl(Path(args.out), curated)
    print(
        "\n".join(
            [
                f"Total in: {stats.total_in}",
                f"Kept: {stats.kept}",
                f"Filtered: {stats.filtered}",
                f"Deduped: {stats.deduped}",
                f"Wrote: {args.out}",
            ]
        )
    )


if __name__ == "__main__":
    _main()
