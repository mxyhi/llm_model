from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class ChatExample:
    messages: tuple[ChatMessage, ...]


@dataclass(frozen=True, slots=True)
class PreferenceExample:
    """
    Pairwise preference data for alignment.

    prompt: conversation history without the final assistant message.
    chosen/rejected: two candidate assistant completions (strings).
    """

    prompt: tuple[ChatMessage, ...]
    chosen: str
    rejected: str

