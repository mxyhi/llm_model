from __future__ import annotations

from datetime import datetime


def _now_seconds_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def main() -> None:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as e:  # pragma: no cover
        raise SystemExit("MCP server requires `pip install mcp`.") from e

    mcp = FastMCP("minillm-builtin")

    @mcp.tool(name="time_now")
    def time_now() -> str:
        """Get current local time with seconds precision (YYYY-MM-DD HH:MM:SS)."""

        return _now_seconds_text()

    mcp.run()


if __name__ == "__main__":
    main()
