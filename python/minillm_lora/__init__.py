"""
minillm_lora：用开源基座（默认 Qwen2.5-0.5B-Instruct）做 LoRA 微调。

设计目标：
- 与 `python/minillm`（从零训练迷你 GPT）共存
- 复用同一种 JSONL 数据格式（messages: [{role, content}, ...]）
- 训练与推理都保持“可解释 + 可跑通”，避免一上来就被工具链淹没
"""

__all__ = ["__version__"]

__version__ = "0.1.0"

