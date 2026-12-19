"""Tiny local stdio MCP server used for real end-to-end MCPManager integration tests.

Compatible with mcp 2.x (MCPServer) and mcp 1.x (FastMCP) fallback.
"""

from __future__ import annotations

import json

try:
    from mcp.server.mcpserver import MCPServer as _ServerClass
except ImportError:
    from mcp.server.fastmcp import FastMCP as _ServerClass  # type: ignore[no-redef]

mcp = _ServerClass("harness-test-mcp")


@mcp.tool()
def echo_upper(text: str) -> str:
    """Return the input text converted to uppercase along with its length."""
    return json.dumps({"upper": text.upper(), "length": len(text)})


@mcp.tool()
def add_numbers(a: float, b: float) -> str:
    """Add two numbers and return their exact sum."""
    return json.dumps({"sum": a + b})


if __name__ == "__main__":
    mcp.run(transport="stdio")
