from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from minillm.types import ChatExample

from .hf_chat import build_chat_texts


def _find_assistant_start_by_offsets(
    *,
    offset_mapping: Sequence[tuple[int, int]],
    prompt_char_len: int,
) -> int:
    """
    为什么用 offset_mapping（字符偏移）：
    - BPE/tokenizer 的分词边界可能因为“后续字符”而发生合并，导致：
      token(prompt) 未必严格是 token(full) 的前缀
    - 但字符偏移是稳定的：我们只要找到“从 prompt 结束位置开始”的 token index
    """
    for i, (start, _end) in enumerate(offset_mapping):
        if start >= prompt_char_len:
            return i
    return len(offset_mapping)


def encode_sft_example(
    *,
    tokenizer: PreTrainedTokenizerBase,
    example: ChatExample,
    max_length: int,
) -> dict[str, torch.Tensor]:
    texts = build_chat_texts(tokenizer, example)

    enc = tokenizer(
        texts.full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )

    input_ids_list = enc["input_ids"]
    attention_mask_list = enc["attention_mask"]
    offsets = enc["offset_mapping"]

    assistant_start = _find_assistant_start_by_offsets(
        offset_mapping=offsets,
        prompt_char_len=len(texts.prompt_text),
    )

    labels_list = list(input_ids_list)
    for i in range(min(assistant_start, len(labels_list))):
        labels_list[i] = -100

    return {
        "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask_list, dtype=torch.long),
        "labels": torch.tensor(labels_list, dtype=torch.long),
    }


class SftChatDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        *,
        examples: Sequence[ChatExample],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int,
    ) -> None:
        self._examples = list(examples)
        self._tokenizer = tokenizer
        self._max_length = max_length

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return encode_sft_example(
            tokenizer=self._tokenizer,
            example=self._examples[idx],
            max_length=self._max_length,
        )


@dataclass(frozen=True, slots=True)
class CausalLmDataCollator:
    pad_token_id: int

    def __call__(self, features: Sequence[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_len = max(int(f["input_ids"].shape[0]) for f in features)

        input_ids = torch.full((len(features), max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(features), max_len), dtype=torch.long)
        labels = torch.full((len(features), max_len), -100, dtype=torch.long)

        for i, f in enumerate(features):
            n = int(f["input_ids"].shape[0])
            input_ids[i, :n] = f["input_ids"]
            attention_mask[i, :n] = f["attention_mask"]
            labels[i, :n] = f["labels"]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

