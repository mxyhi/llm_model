from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from minillm.types import ChatExample, ChatMessage, PreferenceExample

from .hf_dataset import encode_sft_example


def encode_preference_example(
    *,
    tokenizer: PreTrainedTokenizerBase,
    example: PreferenceExample,
    max_length: int,
) -> dict[str, torch.Tensor]:
    prompt = example.prompt

    chosen_ex = ChatExample(messages=prompt + (ChatMessage(role="assistant", content=example.chosen),))
    rejected_ex = ChatExample(messages=prompt + (ChatMessage(role="assistant", content=example.rejected),))

    chosen = encode_sft_example(tokenizer=tokenizer, example=chosen_ex, max_length=max_length)
    rejected = encode_sft_example(tokenizer=tokenizer, example=rejected_ex, max_length=max_length)

    return {
        "chosen_input_ids": chosen["input_ids"],
        "chosen_attention_mask": chosen["attention_mask"],
        "chosen_labels": chosen["labels"],
        "rejected_input_ids": rejected["input_ids"],
        "rejected_attention_mask": rejected["attention_mask"],
        "rejected_labels": rejected["labels"],
    }


class PreferenceChatDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        *,
        examples: Sequence[PreferenceExample],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int,
    ) -> None:
        self._examples = list(examples)
        self._tokenizer = tokenizer
        self._max_length = max_length

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return encode_preference_example(
            tokenizer=self._tokenizer,
            example=self._examples[idx],
            max_length=self._max_length,
        )


@dataclass(frozen=True, slots=True)
class PreferenceDataCollator:
    pad_token_id: int

    def __call__(self, features: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_len = 1
        for f in features:
            max_len = max(max_len, int(f["chosen_input_ids"].shape[0]), int(f["rejected_input_ids"].shape[0]))

        def pad_ids(key: str, pad_value: int) -> torch.Tensor:
            out = torch.full((len(features), max_len), pad_value, dtype=torch.long)
            for i, f in enumerate(features):
                n = int(f[key].shape[0])
                out[i, :n] = f[key]
            return out

        return {
            "chosen_input_ids": pad_ids("chosen_input_ids", self.pad_token_id),
            "chosen_attention_mask": pad_ids("chosen_attention_mask", 0),
            "chosen_labels": pad_ids("chosen_labels", -100),
            "rejected_input_ids": pad_ids("rejected_input_ids", self.pad_token_id),
            "rejected_attention_mask": pad_ids("rejected_attention_mask", 0),
            "rejected_labels": pad_ids("rejected_labels", -100),
        }
