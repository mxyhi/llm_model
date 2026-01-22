from __future__ import annotations

import codecs
from dataclasses import dataclass
from typing import Generator, Iterable, Sequence

import torch

from .tokenizer import ByteTokenizer
from .types import ChatMessage


@dataclass
class _Utf8StreamDecoder:
    """
    关键点：byte-level tokenizer 生成的是“字节”，UTF-8 字符可能由多个字节组成。
    所以流式输出不能简单地每个 byte 都 decode；需要增量解码器避免乱码/丢字。
    """

    _decoder: codecs.IncrementalDecoder

    @classmethod
    def create(cls) -> "_Utf8StreamDecoder":
        dec_cls = codecs.getincrementaldecoder("utf-8")
        return cls(_decoder=dec_cls(errors="strict"))

    def push_byte(self, b: int) -> str:
        return self._decoder.decode(bytes([b]), final=False)

    def finish(self) -> str:
        return self._decoder.decode(b"", final=True)


def _sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int | None,
    rng: torch.Generator,
) -> int:
    # logits: (vocab,)
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    logits = logits / temperature

    if top_k is not None and top_k > 0:
        v, _ = torch.topk(logits, k=min(top_k, logits.numel()))
        cutoff = v[-1]
        logits = torch.where(logits < cutoff, torch.tensor(float("-inf"), device=logits.device), logits)

    probs = torch.softmax(logits, dim=-1)
    token_id = torch.multinomial(probs, num_samples=1, generator=rng).item()
    return int(token_id)


@torch.no_grad()
def generate_tokens(
    model: torch.nn.Module,
    idx: torch.Tensor,
    *,
    max_new_tokens: int,
    block_size: int,
    temperature: float,
    top_k: int | None,
    eos_token_id: int,
    seed: int,
) -> list[int]:
    """
    经典的自回归生成：每次把当前上下文喂给模型，采样下一个 token，再拼回去。
    """
    model.eval()
    device = idx.device
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    out: list[int] = idx[0].tolist()
    for _ in range(max_new_tokens):
        ctx = torch.tensor(out[-block_size:], dtype=torch.long, device=device).unsqueeze(0)
        logits, _ = model(ctx)
        next_id = _sample_next_token(
            logits=logits[0, -1, :],
            temperature=temperature,
            top_k=top_k,
            rng=rng,
        )
        out.append(next_id)
        if next_id == eos_token_id:
            break
    return out


def stream_chat_completion(
    model: torch.nn.Module,
    tokenizer: ByteTokenizer,
    messages: Sequence[ChatMessage],
    *,
    device: torch.device,
    block_size: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    seed: int,
) -> Generator[str, None, None]:
    """
    以“增量文本 delta”的形式流式产出。
    """
    prompt_ids = tokenizer.encode_prompt(messages)
    idx = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)

    token_ids = generate_tokens(
        model,
        idx,
        max_new_tokens=max_new_tokens,
        block_size=block_size,
        temperature=temperature,
        top_k=top_k,
        eos_token_id=tokenizer.special.eos,
        seed=seed,
    )

    # 只输出新生成的部分：去掉 prompt 前缀
    new_ids = token_ids[len(prompt_ids) :]
    decoder = _Utf8StreamDecoder.create()

    for token_id in new_ids:
        if token_id == tokenizer.special.eos:
            break
        if token_id < tokenizer.special.byte_offset:
            continue
        b = token_id - tokenizer.special.byte_offset
        try:
            delta = decoder.push_byte(b)
        except UnicodeDecodeError:
            # 训练初期模型会乱输出字节，UTF-8 可能无效；这里选择忽略这一个 byte。
            continue
        if delta:
            yield delta

    tail = decoder.finish()
    if tail:
        yield tail


def full_chat_completion_text(deltas: Iterable[str]) -> str:
    return "".join(deltas)

