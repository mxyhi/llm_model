from __future__ import annotations

from dataclasses import dataclass

from transformers import PreTrainedTokenizerBase

from minillm.types import ChatExample, ChatMessage


@dataclass(frozen=True, slots=True)
class ChatTexts:
    """
    对同一条样本生成两种文本：
    - prompt_text：仅包含 system/user 等历史，并追加 assistant 的“开始标记”（generation prompt）
    - full_text：包含 assistant 的真实回答（用于训练 labels）
    """

    prompt_text: str
    full_text: str


def _ensure_last_is_assistant(messages: tuple[ChatMessage, ...]) -> None:
    if messages[-1].role != "assistant":
        raise ValueError("For SFT, the last message must be an assistant message.")


def build_chat_texts(tokenizer: PreTrainedTokenizerBase, example: ChatExample) -> ChatTexts:
    """
    第一性原理解释：
    - SFT 的监督信号是：给定 prompt，预测 assistant 的 completion（next-token prediction）
    - 所以我们要把“prompt”和“prompt+completion”都格式化出来
    """
    _ensure_last_is_assistant(example.messages)

    # transformers 的 apply_chat_template 接受 list[dict]
    msgs = [{"role": m.role, "content": m.content} for m in example.messages]
    prompt_msgs = msgs[:-1]

    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=False,
    )
    return ChatTexts(prompt_text=prompt_text, full_text=full_text)

