from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .checkpoint import load_checkpoint
from .generate import full_chat_completion_text, stream_chat_completion
from .mcp_tools import McpToolRunner
from .tool_calling import chat_with_mcp_tools
from .types import ChatMessage


def _detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


Role = Literal["system", "user", "assistant"]


class ApiChatMessage(BaseModel):
    role: Role
    content: str


class ChatCompletionsRequest(BaseModel):
    messages: list[ApiChatMessage] = Field(min_length=1)
    stream: bool = True
    use_tools: bool = True
    max_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)
    top_k: int | None = Field(default=40, ge=1, le=256)
    seed: int = Field(default=42, ge=0)


def create_app(
    *,
    checkpoint: str | Path,
    allowed_origins: list[str],
    mcp_config: str | Path | None = None,
) -> FastAPI:
    device = _detect_device()
    model, tokenizer, model_cfg = load_checkpoint(checkpoint, device=device)

    mcp: McpToolRunner | None = None
    if mcp_config is not None:
        mcp = McpToolRunner.from_config_file(mcp_config)

    app = FastAPI(title="miniLLM API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionsRequest):
        messages = [ChatMessage(role=m.role, content=m.content) for m in req.messages]

        if mcp is not None and req.use_tools:
            def generate_once(msgs: list[ChatMessage]) -> str:
                deltas = stream_chat_completion(
                    model,
                    tokenizer,
                    msgs,
                    device=device,
                    block_size=model_cfg.block_size,
                    max_new_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_k=req.top_k,
                    seed=req.seed,
                )
                return full_chat_completion_text(deltas)

            text = await chat_with_mcp_tools(
                mcp=mcp,
                messages=messages,
                generate_once=generate_once,
                # byte-level + tiny context: keep tool prompt compact
                tools_prompt_max_chars=max(256, model_cfg.block_size * 2),
            )

            if not req.stream:
                return {"text": text}

            def sse_with_text() -> object:
                # Keep UI compatible: still emit {delta: ...} events.
                chunk_size = 32
                for i in range(0, len(text), chunk_size):
                    chunk = text[i : i + chunk_size]
                    yield f"data: {json.dumps({'delta': chunk}, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse_with_text(), media_type="text/event-stream")

        deltas = stream_chat_completion(
            model,
            tokenizer,
            messages,
            device=device,
            block_size=model_cfg.block_size,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            seed=req.seed,
        )

        if not req.stream:
            return {"text": full_chat_completion_text(deltas)}

        def sse() -> object:
            for delta in deltas:
                yield f"data: {json.dumps({'delta': delta}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    return app


def _main() -> None:
    parser = argparse.ArgumentParser(description="Start FastAPI server for miniLLM.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint dir or checkpoint.pt path")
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
    args = parser.parse_args()

    allowed_origins = [o.strip() for o in args.cors.split(",") if o.strip()]
    app = create_app(checkpoint=args.checkpoint, allowed_origins=allowed_origins, mcp_config=args.mcp_config)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    _main()

