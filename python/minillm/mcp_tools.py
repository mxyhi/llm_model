from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Literal


@dataclass(frozen=True, slots=True)
class McpToolSpec:
    server: str
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class McpStdioServer:
    type: Literal["stdio"]
    name: str
    command: str
    args: list[str]
    env: dict[str, str]


@dataclass(frozen=True, slots=True)
class McpHttpServer:
    type: Literal["http"]
    name: str
    url: str
    headers: dict[str, str]


McpServer = McpStdioServer | McpHttpServer


def load_mcp_servers(config_path: str | Path) -> dict[str, McpServer]:
    """Load an MCP server config compatible with common `mcp.json` format.

    Supported schema (subset):
    {
      "mcpServers": {
        "serverName": {
          "command": "npx",
          "args": ["-y", "@modelcontextprotocol/server-time"],
          "env": {"KEY": "VALUE"}
        },
        "httpServer": {
          "url": "http://127.0.0.1:8000/mcp",
          "headers": {"Authorization": "Bearer ..."}
        }
      }
    }
    """
    p = Path(config_path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("mcp config must be a JSON object")

    servers_obj = raw.get("mcpServers")
    if servers_obj is None:
        servers_obj = raw.get("servers")
    if not isinstance(servers_obj, dict) or not servers_obj:
        raise ValueError("mcp config must contain non-empty 'mcpServers' object")

    servers: dict[str, McpServer] = {}
    for name, cfg_obj in servers_obj.items():
        if not isinstance(name, str) or not name:
            raise ValueError("mcp server name must be non-empty string")
        if not isinstance(cfg_obj, dict):
            raise ValueError(f"mcpServers['{name}'] must be an object")

        if "command" in cfg_obj:
            cmd = cfg_obj.get("command")
            if not isinstance(cmd, str) or not cmd:
                raise ValueError(f"mcpServers['{name}'].command must be string")
            args = cfg_obj.get("args", [])
            if not isinstance(args, list) or any(not isinstance(x, str) for x in args):
                raise ValueError(f"mcpServers['{name}'].args must be list[str]")
            env = cfg_obj.get("env", {})
            if not isinstance(env, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in env.items()):
                raise ValueError(f"mcpServers['{name}'].env must be dict[str,str]")
            servers[name] = McpStdioServer(type="stdio", name=name, command=cmd, args=args, env=env)
            continue

        if "url" in cfg_obj:
            url = cfg_obj.get("url")
            if not isinstance(url, str) or not url:
                raise ValueError(f"mcpServers['{name}'].url must be string")
            headers = cfg_obj.get("headers", {})
            if not isinstance(headers, dict) or any(
                not isinstance(k, str) or not isinstance(v, str) for k, v in headers.items()
            ):
                raise ValueError(f"mcpServers['{name}'].headers must be dict[str,str]")
            servers[name] = McpHttpServer(type="http", name=name, url=url, headers=headers)
            continue

        raise ValueError(f"mcpServers['{name}'] must contain either 'command' (stdio) or 'url' (http)")

    return servers


class McpToolRunner:
    def __init__(self, *, servers: dict[str, McpServer]) -> None:
        self._servers = servers

    @classmethod
    def from_config_file(cls, config_path: str | Path) -> "McpToolRunner":
        return cls(servers=load_mcp_servers(config_path))

    @property
    def servers(self) -> dict[str, McpServer]:
        return self._servers

    @asynccontextmanager
    async def _open_session(self, server: McpServer) -> AsyncIterator[Any]:
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("MCP support requires `pip install mcp`") from e

        if isinstance(server, McpStdioServer):
            env = {**os.environ, **server.env} if server.env else None
            params = StdioServerParameters(command=server.command, args=server.args, env=env)
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session
            return

        # http transport
        try:
            from mcp.client.streamable_http import streamable_http_client  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "Your installed `mcp` package does not provide streamable_http_client; "
                "please upgrade `mcp` or use stdio servers."
            ) from e

        async with streamable_http_client(url=server.url, headers=server.headers) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session

    async def list_tools(self) -> list[McpToolSpec]:
        tools: list[McpToolSpec] = []
        for server_name, server in self._servers.items():
            async with self._open_session(server) as session:
                res = await session.list_tools()
                for t in getattr(res, "tools", []):
                    name = getattr(t, "name", "")
                    if not isinstance(name, str) or not name:
                        continue
                    desc = getattr(t, "description", "")
                    if not isinstance(desc, str):
                        desc = ""
                    schema = getattr(t, "inputSchema", {})
                    if not isinstance(schema, dict):
                        schema = {}
                    tools.append(McpToolSpec(server=server_name, name=name, description=desc, input_schema=schema))
        return tools

    async def call_tool(self, *, server: str, name: str, arguments: dict[str, Any] | None) -> str:
        if server not in self._servers:
            raise ValueError(f"Unknown MCP server: {server}")
        if not name:
            raise ValueError("Tool name must be non-empty")
        if arguments is None:
            arguments = {}

        srv = self._servers[server]
        async with self._open_session(srv) as session:
            res = await session.call_tool(name, arguments=arguments)
            return _call_tool_result_to_text(res)


def _call_tool_result_to_text(res: Any) -> str:
    if res is None:
        return ""

    is_error = getattr(res, "isError", False)
    content = getattr(res, "content", None)

    parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            text = getattr(item, "text", None)
            if isinstance(text, str):
                parts.append(text)
                continue
            # fallback: best-effort JSON
            parts.append(json.dumps(_to_jsonable(item), ensure_ascii=False))
    else:
        parts.append(json.dumps(_to_jsonable(res), ensure_ascii=False))

    out = "\n".join([p for p in parts if p])
    if is_error:
        return f"[MCP_TOOL_ERROR]\n{out}" if out else "[MCP_TOOL_ERROR]"
    return out


def _to_jsonable(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump()
        except Exception:
            pass
    if hasattr(obj, "dict"):
        try:
            return obj.dict()
        except Exception:
            pass
    return str(obj)
