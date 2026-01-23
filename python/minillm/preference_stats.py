from __future__ import annotations

import argparse
from dataclasses import dataclass

from .preference_data import read_preference_jsonl


@dataclass(frozen=True, slots=True)
class Stats:
    n: int
    avg_prompt_chars: float
    avg_chosen_chars: float
    avg_rejected_chars: float
    same_chosen_rejected: int
    chosen_shorter: int


def compute_stats(path: str) -> Stats:
    exs = read_preference_jsonl(path)
    if not exs:
        return Stats(
            n=0,
            avg_prompt_chars=0.0,
            avg_chosen_chars=0.0,
            avg_rejected_chars=0.0,
            same_chosen_rejected=0,
            chosen_shorter=0,
        )

    prompt_chars = 0
    chosen_chars = 0
    rejected_chars = 0
    same = 0
    chosen_shorter = 0

    for ex in exs:
        prompt_chars += sum(len(m.content) for m in ex.prompt)
        chosen_chars += len(ex.chosen)
        rejected_chars += len(ex.rejected)
        if ex.chosen.strip() == ex.rejected.strip():
            same += 1
        if len(ex.chosen) < len(ex.rejected):
            chosen_shorter += 1

    n = len(exs)
    return Stats(
        n=n,
        avg_prompt_chars=prompt_chars / n,
        avg_chosen_chars=chosen_chars / n,
        avg_rejected_chars=rejected_chars / n,
        same_chosen_rejected=same,
        chosen_shorter=chosen_shorter,
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description="Quick stats for preference JSONL.")
    parser.add_argument("--data", type=str, required=True)
    args = parser.parse_args()

    s = compute_stats(args.data)
    print(
        "\n".join(
            [
                f"Examples: {s.n}",
                f"Avg prompt chars: {s.avg_prompt_chars:.1f}",
                f"Avg chosen chars: {s.avg_chosen_chars:.1f}",
                f"Avg rejected chars: {s.avg_rejected_chars:.1f}",
                f"Same chosen/rejected: {s.same_chosen_rejected}",
                f"Chosen shorter than rejected: {s.chosen_shorter}",
            ]
        )
    )


if __name__ == "__main__":
    _main()
