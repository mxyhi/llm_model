from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import PreTrainedTokenizerBase

from minillm.data import read_jsonl
from minillm.preference_data import write_preference_jsonl
from minillm.types import ChatExample, PreferenceExample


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
class CliArgs:
    base_model: str
    adapter: str | None
    data: str
    out: str
    max_new_tokens: int
    temperature: float
    top_k: int | None
    seed: int
    limit: int | None


def _parse_args() -> CliArgs:
    parser = argparse.ArgumentParser(
        description="Build a preference dataset from chat SFT data by generating a 'rejected' answer with a model.",
    )
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="Optional LoRA adapter to generate rejected answers (default: base model).",
    )
    parser.add_argument("--data", type=str, default="data/sample.jsonl", help="Chat SFT JSONL (messages format)")
    parser.add_argument("--out", type=str, default="data/sample.preference.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    ns = parser.parse_args()
    return CliArgs(**vars(ns))


def _load_tokenizer(base_model: str) -> PreTrainedTokenizerBase:
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    return tok


def _load_model(*, base_model: str, adapter: str | None, device: torch.device) -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=_pick_dtype(device), low_cpu_mem_usage=True)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    model.to(device)
    return model


def _ensure_last_is_assistant(ex: ChatExample) -> None:
    if ex.messages[-1].role != "assistant":
        raise ValueError("SFT chat example must end with assistant message")


@torch.no_grad()
def _generate_rejected(
    *,
    tokenizer: PreTrainedTokenizerBase,
    model: torch.nn.Module,
    device: torch.device,
    prompt_messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    seed: int,
) -> str:
    prompt_text = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    torch.manual_seed(seed)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_k=top_k,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    prompt_len = int(inputs["input_ids"].shape[1])
    new_ids = out[0, prompt_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def _main() -> None:
    args = _parse_args()
    device = _detect_device()

    tokenizer = _load_tokenizer(args.base_model)
    model = _load_model(base_model=args.base_model, adapter=args.adapter, device=device)

    chat_examples = read_jsonl(args.data)
    if args.limit is not None:
        chat_examples = chat_examples[: args.limit]

    pref: list[PreferenceExample] = []
    for ex in tqdm(chat_examples, desc="make_pref", unit="ex"):
        _ensure_last_is_assistant(ex)
        prompt = ex.messages[:-1]
        chosen = ex.messages[-1].content
        prompt_msgs = [{"role": m.role, "content": m.content} for m in prompt]
        rejected = _generate_rejected(
            tokenizer=tokenizer,
            model=model,
            device=device,
            prompt_messages=prompt_msgs,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
        )
        pref.append(PreferenceExample(prompt=prompt, chosen=chosen, rejected=rejected))

    out_path = Path(args.out)
    write_preference_jsonl(out_path, pref)
    print(f"Wrote preference dataset: {out_path} ({len(pref)} examples)")


if __name__ == "__main__":
    _main()
