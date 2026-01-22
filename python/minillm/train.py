from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from tqdm import tqdm

from .checkpoint import save_checkpoint
from .config import ModelConfig, TrainConfig
from .data import read_jsonl
from .model import GPT
from .tokenizer import ByteTokenizer
from .training_data import build_token_stream, get_batch, split_examples


@dataclass(frozen=True, slots=True)
class _RunContext:
    data_path: Path
    run_name: str
    seed: int
    device: torch.device
    tokenizer: ByteTokenizer
    model_cfg: ModelConfig
    train_cfg: TrainConfig


def _detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Apple Silicon
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def _estimate_loss(
    model: GPT,
    token_stream: torch.Tensor,
    *,
    batch_size: int,
    block_size: int,
    device: torch.device,
    eval_steps: int,
) -> float:
    model.eval()
    losses: list[float] = []
    for _ in range(eval_steps):
        x, y = get_batch(token_stream, batch_size=batch_size, block_size=block_size, device=device)
        _, loss = model(x, y)
        if loss is None:
            raise RuntimeError("loss is None")
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def _prepare_token_streams(
    *,
    data_path: Path,
    tokenizer: ByteTokenizer,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    examples = read_jsonl(data_path)
    split = split_examples(examples, seed=seed, train_ratio=0.95)
    train_stream = build_token_stream(split.train, tokenizer)
    val_stream = build_token_stream(split.val, tokenizer)
    return train_stream, val_stream


def _build_configs(
    *,
    tokenizer: ByteTokenizer,
    block_size: int,
    n_layer: int,
    n_head: int,
    n_embd: int,
    dropout: float,
    seed: int,
    batch_size: int,
    max_steps: int,
    learning_rate: float,
    weight_decay: float,
    grad_clip: float,
    eval_interval: int,
    eval_steps: int,
) -> tuple[ModelConfig, TrainConfig]:
    model_cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=dropout,
    )
    train_cfg = TrainConfig(
        seed=seed,
        batch_size=batch_size,
        max_steps=max_steps,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        eval_interval=eval_interval,
        eval_steps=eval_steps,
    )
    return model_cfg, train_cfg


def _train_one_step(
    *,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    train_stream: torch.Tensor,
    train_cfg: TrainConfig,
    model_cfg: ModelConfig,
    device: torch.device,
) -> float:
    x, y = get_batch(
        train_stream,
        batch_size=train_cfg.batch_size,
        block_size=model_cfg.block_size,
        device=device,
    )
    _, loss = model(x, y)
    if loss is None:
        raise RuntimeError("loss is None")

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_cfg.grad_clip)
    optimizer.step()
    return float(loss.item())


def _run_training_loop(
    *,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    train_stream: torch.Tensor,
    val_stream: torch.Tensor,
    train_cfg: TrainConfig,
    model_cfg: ModelConfig,
    device: torch.device,
) -> None:
    t0 = time.time()
    pbar = tqdm(range(1, train_cfg.max_steps + 1), desc="train", unit="step")
    for step in pbar:
        train_loss = _train_one_step(
            model=model,
            optimizer=optimizer,
            train_stream=train_stream,
            train_cfg=train_cfg,
            model_cfg=model_cfg,
            device=device,
        )

        if step % train_cfg.eval_interval == 0 or step == 1:
            val_loss = _estimate_loss(
                model,
                val_stream,
                batch_size=train_cfg.batch_size,
                block_size=model_cfg.block_size,
                device=device,
                eval_steps=train_cfg.eval_steps,
            )
            elapsed = time.time() - t0
            pbar.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}", sec=f"{elapsed:.1f}")


def _train(
    ctx: _RunContext,
) -> None:
    torch.manual_seed(ctx.seed)

    train_stream, val_stream = _prepare_token_streams(
        data_path=ctx.data_path,
        tokenizer=ctx.tokenizer,
        seed=ctx.seed,
    )
    model = GPT(ctx.model_cfg).to(ctx.device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=ctx.train_cfg.learning_rate,
        weight_decay=ctx.train_cfg.weight_decay,
    )

    out_dir = Path("checkpoints") / ctx.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    _run_training_loop(
        model=model,
        optimizer=optimizer,
        train_stream=train_stream,
        val_stream=val_stream,
        train_cfg=ctx.train_cfg,
        model_cfg=ctx.model_cfg,
        device=ctx.device,
    )

    save_checkpoint(
        out_dir,
        model=model,
        model_config=ctx.model_cfg,
        train_config=ctx.train_cfg,
        tokenizer=ctx.tokenizer,
        step=ctx.train_cfg.max_steps,
    )
    print(f"Saved checkpoint to: {out_dir / 'checkpoint.pt'}")


def _main() -> None:
    parser = argparse.ArgumentParser(description="Train a tiny GPT from scratch (byte-level tokenizer).")
    parser.add_argument("--data", type=str, default="data/sample.jsonl", help="JSONL dataset path")
    parser.add_argument("--run", type=str, default="demo", help="Run name (checkpoint dir under python/checkpoints/)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])

    # model size（默认很小，CPU 可跑）
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)

    # train
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--eval-steps", type=int, default=20)

    args = parser.parse_args()

    device = _detect_device() if args.device == "auto" else torch.device(args.device)
    data_path = Path(args.data)

    tokenizer = ByteTokenizer()
    model_cfg, train_cfg = _build_configs(
        tokenizer=tokenizer,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        seed=args.seed,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        eval_interval=args.eval_interval,
        eval_steps=args.eval_steps,
    )

    _train(
        _RunContext(
            data_path=data_path,
            run_name=args.run,
            seed=args.seed,
            device=device,
            tokenizer=tokenizer,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
        )
    )


if __name__ == "__main__":
    _main()
