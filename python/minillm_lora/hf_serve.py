from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path
from typing import Literal
from typing import cast

import torch
import uvicorn
from fastapi import FastAPI
from fastapi import Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from transformers import PreTrainedTokenizerBase

from minillm.types import ChatMessage
from minillm.mcp_tools import McpServer, McpStdioServer, McpToolRunner, load_mcp_servers
from minillm.tool_calling import chat_with_mcp_tools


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


Role = Literal["system", "user", "assistant"]


class ApiChatMessage(BaseModel):
    role: Role
    content: str


class ChatCompletionsRequest(BaseModel):
    messages: list[ApiChatMessage] = Field(min_length=1)
    stream: bool = True
    use_tools: bool = True
    max_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)
    top_k: int | None = Field(default=40, ge=1, le=256)
    seed: int = Field(default=42, ge=0)


def _load_base_and_adapter(
    *,
    base_model: str,
    adapter: str | Path,
) -> tuple[PreTrainedTokenizerBase, torch.nn.Module, torch.device]:
    device = _detect_device()
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=_pick_dtype(device), low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    model.to(device)
    return tokenizer, model, device


def _start_generation(
    *,
    tokenizer: PreTrainedTokenizerBase,
    model: torch.nn.Module,
    device: torch.device,
    messages: list[ChatMessage],
    req: ChatCompletionsRequest,
) -> tuple[TextIteratorStreamer, threading.Thread]:
    prompt = tokenizer.apply_chat_template(
        [{"role": m.role, "content": m.content} for m in messages],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    torch.manual_seed(req.seed)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    gen_kwargs = {
        **inputs,
        "streamer": streamer,
        "max_new_tokens": req.max_tokens,
        "do_sample": True,
        "temperature": req.temperature,
        "top_k": req.top_k,
        "eos_token_id": tokenizer.eos_token_id,
    }
    thread = threading.Thread(target=model.generate, kwargs=gen_kwargs, daemon=True)
    thread.start()
    return streamer, thread


async def health() -> dict[str, str]:
    return {"status": "ok"}


async def chat_completions(req: ChatCompletionsRequest, request: Request):
    tokenizer = cast(PreTrainedTokenizerBase, request.app.state.tokenizer)
    model = cast(torch.nn.Module, request.app.state.model)
    device = cast(torch.device, request.app.state.device)
    mcp = cast(McpToolRunner | None, getattr(request.app.state, "mcp", None))

    messages = [ChatMessage(role=m.role, content=m.content) for m in req.messages]

    if mcp is not None and req.use_tools:
        def generate_once(msgs: list[ChatMessage]) -> str:
            prompt = tokenizer.apply_chat_template(
                [{"role": m.role, "content": m.content} for m in msgs],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            torch.manual_seed(req.seed)
            out = model.generate(
                **inputs,
                max_new_tokens=req.max_tokens,
                do_sample=True,
                temperature=req.temperature,
                top_k=req.top_k,
                eos_token_id=tokenizer.eos_token_id,
            )
            prompt_len = int(inputs["input_ids"].shape[1])
            new_ids = out[0, prompt_len:]
            return tokenizer.decode(new_ids, skip_special_tokens=True)

        text = await chat_with_mcp_tools(
            mcp=mcp,
            messages=messages,
            generate_once=generate_once,
            tools_prompt_max_chars=6000,
        )

        if not req.stream:
            return {"text": text}

        def sse_with_text() -> object:
            chunk_size = 64
            for i in range(0, len(text), chunk_size):
                chunk = text[i : i + chunk_size]
                yield f"data: {json.dumps({'delta': chunk}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse_with_text(), media_type="text/event-stream")
    streamer, thread = _start_generation(tokenizer=tokenizer, model=model, device=device, messages=messages, req=req)

    if not req.stream:
        chunks: list[str] = []
        for chunk in streamer:
            chunks.append(chunk)
        thread.join()
        return {"text": "".join(chunks)}

    def sse() -> object:
        for chunk in streamer:
            yield f"data: {json.dumps({'delta': chunk}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


def create_app(*, base_model: str, adapter: str | Path, allowed_origins: list[str]) -> FastAPI:
    tokenizer, model, device = _load_base_and_adapter(base_model=base_model, adapter=adapter)

    app = FastAPI(title="miniLLM LoRA API", version="0.1.0")
    app.state.tokenizer = tokenizer
    app.state.model = model
    app.state.device = device

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_api_route("/health", health, methods=["GET"])
    app.add_api_route("/v1/chat/completions", chat_completions, methods=["POST"])
    return app


def _main() -> None:
    parser = argparse.ArgumentParser(description="Start LoRA-backed chat API (base model + adapter).")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", type=str, required=True, help="LoRA adapter directory (save_pretrained output)")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--cors",
        type=str,
        default="http://127.0.0.1:5173,http://localhost:5173",
        help="Comma-separated allowed CORS origins for the web UI",
    )
    parser.add_argument(
        "--mcp-config",
        type=str,
        default=None,
        help="Optional MCP config (mcp.json) to enable tool calling",
    )
    parser.add_argument(
        "--mcp-builtin-time",
        action="store_true",
        help="Enable built-in MCP tool: builtin_time.time_now (current time to seconds)",
    )
    args = parser.parse_args()

    allowed_origins = [o.strip() for o in args.cors.split(",") if o.strip()]

    app = create_app(base_model=args.base_model, adapter=args.adapter, allowed_origins=allowed_origins)

    servers: dict[str, McpServer] = {}
    if args.mcp_config is not None:
        servers.update(load_mcp_servers(args.mcp_config))
    if args.mcp_builtin_time:
        pkg_root = Path(__file__).resolve().parent.parent
        existing_pythonpath = os.environ.get("PYTHONPATH")
        pythonpath = str(pkg_root) if not existing_pythonpath else f"{pkg_root}{os.pathsep}{existing_pythonpath}"
        servers.setdefault(
            "builtin_time",
            McpStdioServer(
                type="stdio",
                name="builtin_time",
                command=sys.executable,
                args=["-m", "minillm.mcp_builtin_time_server"],
                env={"PYTHONPATH": pythonpath},
            ),
        )

    if servers:
        app.state.mcp = McpToolRunner(servers=servers)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    _main()
