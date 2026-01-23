from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from transformers import PreTrainedTokenizerBase

from minillm.data import read_jsonl

from .hf_dataset import CausalLmDataCollator, SftChatDataset


def _detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _pick_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32


@dataclass(frozen=True, slots=True)
class TrainCliArgs:
    base_model: str
    data: str
    out: str
    max_length: int
    max_steps: int
    batch_size: int
    grad_accum: int
    lr: float
    warmup_ratio: float
    lr_scheduler: str
    group_by_length: bool
    seed: int
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    lora_target: str


@dataclass(frozen=True, slots=True)
class LoraHyperParams:
    r: int
    alpha: int
    dropout: float
    target_modules: tuple[str, ...]


def _parse_args() -> TrainCliArgs:
    parser = argparse.ArgumentParser(description="LoRA SFT for Qwen2.5-0.5B-Instruct (and similar chat models).")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--data", type=str, default="data/sample.jsonl")
    parser.add_argument("--out", type=str, default="checkpoints_lora/qwen-demo")
    parser.add_argument("--max-length", type=int, default=512)

    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1, help="per-device train batch size")
    parser.add_argument("--grad-accum", type=int, default=8, help="gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument(
        "--lr-scheduler",
        type=str,
        default="constant",
        help="One of: constant, linear, cosine, cosine_with_restarts, polynomial",
    )
    parser.add_argument(
        "--group-by-length",
        action="store_true",
        help="Reduce padding by grouping samples of similar lengths (more useful with batch_size>1).",
    )
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj",
        help="Comma-separated module names to inject LoRA into",
    )
    ns = parser.parse_args()
    return TrainCliArgs(**vars(ns))


def _normalize_lora_hparams(args: TrainCliArgs) -> LoraHyperParams:
    return LoraHyperParams(
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        target_modules=tuple(s.strip() for s in args.lora_target.split(",") if s.strip()),
    )


def _load_tokenizer(base_model: str) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    # 为了更安全地截断长对话：从左侧截断，尽量保留末尾（assistant 输出区域）
    tokenizer.truncation_side = "left"
    return tokenizer


def _load_base_model(base_model: str, *, device: torch.device) -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=_pick_dtype(device),
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    return model


def _apply_lora(model: torch.nn.Module, hp: LoraHyperParams) -> torch.nn.Module:
    lora_cfg = LoraConfig(
        r=hp.r,
        lora_alpha=hp.alpha,
        lora_dropout=hp.dropout,
        target_modules=list(hp.target_modules),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    return get_peft_model(model, lora_cfg)


def _build_training_args(args: TrainCliArgs, out_dir: Path) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(out_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler,
        group_by_length=args.group_by_length,
        logging_steps=5,
        save_steps=max(1, args.max_steps // 2),
        save_total_limit=2,
        report_to=[],
        remove_unused_columns=False,
        data_seed=args.seed,
        seed=args.seed,
        dataloader_pin_memory=False,
        optim="adamw_torch",
    )


def _write_meta(out_dir: Path, *, base_model: str, hp: LoraHyperParams, train_args: TrainingArguments) -> None:
    meta = {
        "base_model": base_model,
        "lora": asdict(hp),
        "training": {
            "max_steps": train_args.max_steps,
            "per_device_train_batch_size": train_args.per_device_train_batch_size,
            "gradient_accumulation_steps": train_args.gradient_accumulation_steps,
            "learning_rate": train_args.learning_rate,
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _train_and_save(
    *,
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    train_args: TrainingArguments,
    data_path: str,
    max_length: int,
    out_dir: Path,
    base_model: str,
    hp: LoraHyperParams,
) -> None:
    examples = read_jsonl(data_path)
    ds = SftChatDataset(examples=examples, tokenizer=tokenizer, max_length=max_length)
    collator = CausalLmDataCollator(pad_token_id=int(tokenizer.pad_token_id))

    trainer = Trainer(model=model, args=train_args, train_dataset=ds, data_collator=collator)
    trainer.train()

    trainer.model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    _write_meta(out_dir, base_model=base_model, hp=hp, train_args=train_args)


def _main() -> None:
    args = _parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = _detect_device()
    torch.manual_seed(args.seed)

    tokenizer = _load_tokenizer(args.base_model)
    model = _load_base_model(args.base_model, device=device)

    hp = _normalize_lora_hparams(args)
    model = _apply_lora(model, hp)
    model.print_trainable_parameters()

    train_args = _build_training_args(args, out_dir)
    _train_and_save(
        model=model,
        tokenizer=tokenizer,
        train_args=train_args,
        data_path=args.data,
        max_length=args.max_length,
        out_dir=out_dir,
        base_model=args.base_model,
        hp=hp,
    )
    print(f"Saved LoRA adapter to: {out_dir}")


if __name__ == "__main__":
    _main()
