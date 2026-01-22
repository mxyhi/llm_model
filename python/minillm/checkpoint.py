from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig, TrainConfig
from .model import GPT
from .tokenizer import ByteTokenizer, SpecialTokenIds


def save_checkpoint(
    out_dir: str | Path,
    *,
    model: GPT,
    model_config: ModelConfig,
    train_config: TrainConfig,
    tokenizer: ByteTokenizer,
    step: int,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ckpt_path = out / "checkpoint.pt"
    payload: dict[str, Any] = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "model_config": model_config.to_dict(),
        "train_config": train_config.to_dict(),
        "special_token_ids": asdict(tokenizer.special),
    }
    torch.save(payload, ckpt_path)

    meta_path = out / "meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "step": step,
                "model_config": model_config.to_dict(),
                "train_config": train_config.to_dict(),
                "special_token_ids": asdict(tokenizer.special),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return ckpt_path


def load_checkpoint(
    checkpoint_dir: str | Path,
    *,
    device: torch.device,
) -> tuple[GPT, ByteTokenizer, ModelConfig]:
    p = Path(checkpoint_dir)
    ckpt_path = p / "checkpoint.pt" if p.is_dir() else p
    payload = torch.load(ckpt_path, map_location=device)

    model_cfg = ModelConfig(**payload["model_config"])
    special = SpecialTokenIds(**payload["special_token_ids"])
    tokenizer = ByteTokenizer(special=special)

    model = GPT(model_cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, tokenizer, model_cfg

