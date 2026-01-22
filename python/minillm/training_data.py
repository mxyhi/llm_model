from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

import torch

from .tokenizer import ByteTokenizer
from .types import ChatExample


@dataclass(frozen=True, slots=True)
class SplitData:
    train: tuple[ChatExample, ...]
    val: tuple[ChatExample, ...]


def split_examples(
    examples: Sequence[ChatExample],
    *,
    seed: int,
    train_ratio: float,
) -> SplitData:
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be in (0, 1)")

    rng = random.Random(seed)
    shuffled = list(examples)
    rng.shuffle(shuffled)

    n_train = max(1, int(len(shuffled) * train_ratio))
    train = tuple(shuffled[:n_train])
    val = tuple(shuffled[n_train:]) or tuple(shuffled[-1:])
    return SplitData(train=train, val=val)


def build_token_stream(examples: Sequence[ChatExample], tokenizer: ByteTokenizer) -> torch.Tensor:
    """
    把多条对话拼成一条长 token 序列，训练时随机采样窗口。
    这是最接近 nanoGPT 的数据管线：简单、可控、易理解。
    """
    ids: list[int] = []
    for ex in examples:
        ids.extend(tokenizer.encode_messages(ex.messages, add_bos=True))
    return torch.tensor(ids, dtype=torch.long)


def get_batch(
    token_stream: torch.Tensor,
    *,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    从长序列中随机截取 (x, y)：
    - x: [t0, t1, ..., t_{T-1}]
    - y: [t1, t2, ..., t_T]
    """
    if token_stream.ndim != 1:
        raise ValueError("token_stream must be 1D")
    if token_stream.numel() <= block_size + 1:
        raise ValueError("token_stream too small for block_size")

    # 随机起点（向量化）
    max_start = token_stream.numel() - block_size - 1
    starts = torch.randint(0, max_start, (batch_size,))

    x_list = [token_stream[s : s + block_size] for s in starts.tolist()]
    y_list = [token_stream[s + 1 : s + block_size + 1] for s in starts.tolist()]

    x = torch.stack(x_list).to(device)
    y = torch.stack(y_list).to(device)
    return x, y

