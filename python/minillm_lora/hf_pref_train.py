from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from transformers import PreTrainedTokenizerBase

from minillm.preference_data import read_preference_jsonl

from .hf_preference_dataset import PreferenceChatDataset, PreferenceDataCollator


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
    algo: str
    max_length: int
    max_steps: int
    batch_size: int
    grad_accum: int
    lr: float
    warmup_ratio: float
    lr_scheduler: str
    group_by_length: bool
    seed: int
    beta: float
    gamma: float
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
    parser = argparse.ArgumentParser(description="Preference alignment training (SimPO/DPO) with LoRA adapters.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--data", type=str, required=True, help="Preference JSONL with {prompt, chosen, rejected}")
    parser.add_argument("--out", type=str, default="checkpoints_lora/qwen-pref")
    parser.add_argument("--algo", type=str, default="simpo", choices=["simpo", "dpo"])

    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument(
        "--lr-scheduler",
        type=str,
        default="constant",
        help="One of: constant, linear, cosine, cosine_with_restarts, polynomial",
    )
    parser.add_argument("--group-by-length", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--beta", type=float, default=2.0, help="Scaling for preference loss (SimPO) / temperature (DPO)")
    parser.add_argument("--gamma", type=float, default=0.5, help="Target margin for SimPO (ignored by DPO)")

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


def _sequence_logps(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (sum_logp, lengths) over non -100 label positions (completion only)."""
    # logits: [B, T, V]
    # labels: [B, T]
    logits = logits[:, :-1, :]
    labels = labels[:, 1:]

    log_probs = torch.log_softmax(logits, dim=-1)
    mask = labels != -100
    labels_safe = labels.clamp(min=0)
    token_logp = log_probs.gather(-1, labels_safe.unsqueeze(-1)).squeeze(-1)
    token_logp = token_logp * mask
    sum_logp = token_logp.sum(dim=1)
    lengths = mask.sum(dim=1)
    return sum_logp, lengths


class PreferenceTrainer(Trainer):
    def __init__(
        self,
        *args: Any,
        algo: str,
        beta: float,
        gamma: float,
        ref_model: torch.nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._algo = algo
        self._beta = beta
        self._gamma = gamma
        self._ref_model = ref_model

    def compute_loss(self, model: torch.nn.Module, inputs: dict[str, Any], return_outputs: bool = False):
        chosen_input_ids = inputs["chosen_input_ids"]
        chosen_attention_mask = inputs["chosen_attention_mask"]
        chosen_labels = inputs["chosen_labels"]
        rejected_input_ids = inputs["rejected_input_ids"]
        rejected_attention_mask = inputs["rejected_attention_mask"]
        rejected_labels = inputs["rejected_labels"]

        input_ids = torch.cat([chosen_input_ids, rejected_input_ids], dim=0)
        attention_mask = torch.cat([chosen_attention_mask, rejected_attention_mask], dim=0)
        labels = torch.cat([chosen_labels, rejected_labels], dim=0)

        out = model(input_ids=input_ids, attention_mask=attention_mask)
        pi_sum_logp, pi_lens = _sequence_logps(out.logits, labels)
        pi_chosen, pi_rejected = pi_sum_logp.chunk(2, dim=0)
        len_chosen, len_rejected = pi_lens.chunk(2, dim=0)
        len_chosen = len_chosen.clamp(min=1)
        len_rejected = len_rejected.clamp(min=1)

        if self._algo == "simpo":
            r_chosen = (self._beta * pi_chosen) / len_chosen
            r_rejected = (self._beta * pi_rejected) / len_rejected
            logits = (r_chosen - r_rejected) - self._gamma
            loss = (-F.logsigmoid(logits)).mean()
            return (loss, out) if return_outputs else loss

        # DPO: use the base model (LoRA disabled) as reference, without allocating a 2nd model.
        ref_sum_logp: torch.Tensor
        with torch.no_grad():
            m = getattr(model, "module", model)
            disable_adapter = getattr(m, "disable_adapter", None)
            was_training = m.training
            m.eval()
            try:
                if disable_adapter is not None:
                    with disable_adapter():
                        ref_out = m(input_ids=input_ids, attention_mask=attention_mask)
                elif self._ref_model is not None:
                    self._ref_model.eval()
                    ref_out = self._ref_model(input_ids=input_ids, attention_mask=attention_mask)
                else:
                    raise RuntimeError(
                        "DPO requires a reference model: install a peft version with disable_adapter(), or pass ref_model."
                    )
            finally:
                m.train(was_training)
            ref_sum_logp, _ref_lens = _sequence_logps(ref_out.logits, labels)

        ref_chosen, ref_rejected = ref_sum_logp.chunk(2, dim=0)
        pi_diff = pi_chosen - pi_rejected
        ref_diff = ref_chosen - ref_rejected
        logits = self._beta * (pi_diff - ref_diff)
        loss = (-F.logsigmoid(logits)).mean()
        return (loss, out) if return_outputs else loss


def _write_meta(out_dir: Path, *, args: TrainCliArgs, hp: LoraHyperParams, train_args: TrainingArguments) -> None:
    meta = {
        "base_model": args.base_model,
        "algo": args.algo,
        "beta": args.beta,
        "gamma": args.gamma,
        "lora": asdict(hp),
        "training": {
            "max_steps": train_args.max_steps,
            "per_device_train_batch_size": train_args.per_device_train_batch_size,
            "gradient_accumulation_steps": train_args.gradient_accumulation_steps,
            "learning_rate": train_args.learning_rate,
            "warmup_ratio": train_args.warmup_ratio,
            "lr_scheduler_type": str(train_args.lr_scheduler_type),
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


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
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    train_args = _build_training_args(args, out_dir)

    examples = read_preference_jsonl(args.data)
    ds = PreferenceChatDataset(examples=examples, tokenizer=tokenizer, max_length=args.max_length)
    collator = PreferenceDataCollator(pad_token_id=int(tokenizer.pad_token_id))

    ref_model: torch.nn.Module | None = None
    m = getattr(model, "module", model)
    if args.algo == "dpo" and getattr(m, "disable_adapter", None) is None:
        ref_model = _load_base_model(args.base_model, device=device)
        ref_model.to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False

    trainer = PreferenceTrainer(
        model=model,
        args=train_args,
        train_dataset=ds,
        data_collator=collator,
        algo=args.algo,
        beta=args.beta,
        gamma=args.gamma,
        ref_model=ref_model,
    )
    trainer.train()

    trainer.model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    _write_meta(out_dir, args=args, hp=hp, train_args=train_args)
    print(f"Saved LoRA adapter to: {out_dir}")


if __name__ == "__main__":
    _main()
