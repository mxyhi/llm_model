from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class ModelConfig:
    vocab_size: int
    block_size: int
    n_layer: int
    n_head: int
    n_embd: int
    dropout: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TrainConfig:
    seed: int
    batch_size: int
    max_steps: int
    learning_rate: float
    weight_decay: float
    grad_clip: float
    eval_interval: int
    eval_steps: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

