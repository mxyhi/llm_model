from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .types import ChatMessage, Role

# -----------------------------
# 第一性原理：Tokenizer 是“把文本映射成整数序列”的函数。
#
# 真实 LLM 常用 Byte-level BPE 等更复杂的 tokenizer。
# 这里为了可解释性与可跑通，我们选择“字节级 tokenizer”：
#
# - 任意 Unicode 文本都能转为 UTF-8 bytes（0~255）
# - 把每个 byte 映射到一个 token id
# - 额外保留少量 special tokens（BOS/EOS/角色）
# -----------------------------


@dataclass(frozen=True, slots=True)
class SpecialTokenIds:
    pad: int = 0
    bos: int = 1
    eos: int = 2
    user: int = 3
    assistant: int = 4
    system: int = 5

    @property
    def byte_offset(self) -> int:
        return 6


class ByteTokenizer:
    def __init__(self, special: SpecialTokenIds | None = None) -> None:
        self._special = special or SpecialTokenIds()

    @property
    def special(self) -> SpecialTokenIds:
        return self._special

    @property
    def vocab_size(self) -> int:
        # 6 个 special tokens + 256 个 byte tokens
        return self.special.byte_offset + 256

    def _byte_to_id(self, b: int) -> int:
        if not 0 <= b <= 255:
            raise ValueError(f"byte out of range: {b}")
        return self.special.byte_offset + b

    def _id_to_byte(self, token_id: int) -> int | None:
        if token_id < self.special.byte_offset:
            return None
        b = token_id - self.special.byte_offset
        if 0 <= b <= 255:
            return b
        return None

    def encode_text(self, text: str) -> list[int]:
        data = text.encode("utf-8")
        return [self._byte_to_id(b) for b in data]

    def decode_text(self, ids: Sequence[int], *, skip_special: bool = True) -> str:
        # 注意：byte-level 生成时可能会出现非法 UTF-8；这里选择 replace，
        # 便于调试（不会抛异常导致服务崩）。
        byte_list: list[int] = []
        for token_id in ids:
            b = self._id_to_byte(token_id)
            if b is None:
                if skip_special:
                    continue
                # 将 special token 可视化（便于 debug）
                byte_list.extend(f"<{token_id}>".encode("utf-8"))
                continue
            byte_list.append(b)
        return bytes(byte_list).decode("utf-8", errors="replace")

    def role_token_id(self, role: Role) -> int:
        if role == "user":
            return self.special.user
        if role == "assistant":
            return self.special.assistant
        if role == "system":
            return self.special.system
        raise ValueError(f"unknown role: {role}")

    def encode_messages(self, messages: Sequence[ChatMessage], *, add_bos: bool = True) -> list[int]:
        """
        编码一段多轮消息，训练时使用。

        格式（token ids）：
        [BOS] [ROLE] <bytes(content)> [EOS] [ROLE] <bytes(content)> [EOS] ...

        说明：
        - 每条消息都以 EOS 结尾，让模型学到“边界”
        - ROLE token 显式告诉模型当前是谁在说话
        """
        ids: list[int] = []
        if add_bos:
            ids.append(self.special.bos)
        for msg in messages:
            ids.append(self.role_token_id(msg.role))
            ids.extend(self.encode_text(msg.content))
            ids.append(self.special.eos)
        return ids

    def encode_prompt(self, messages: Sequence[ChatMessage]) -> list[int]:
        """
        推理时使用：把历史消息编码后，追加一个 ASSISTANT 角色 token，
        作为“请你开始回答”的提示。
        """
        ids = self.encode_messages(messages, add_bos=True)
        ids.append(self.special.assistant)
        return ids

    def iter_bytes(self, ids: Iterable[int]) -> Iterable[int]:
        """
        把 token id 流映射成 byte 流（跳过 special tokens）。
        用于流式解码（UTF-8 需要增量解码器）。
        """
        for token_id in ids:
            b = self._id_to_byte(token_id)
            if b is None:
                continue
            yield b

