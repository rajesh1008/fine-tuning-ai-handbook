"""An MCP-shaped registry over the desk tools, in process, no network.

The messages follow the Model Context Protocol's tools/list and tools/call
shapes closely enough to show the invisible infrastructure, without
standing up a subprocess server in the lab.
"""
from __future__ import annotations

from .api import DeskAPI, ToolError, format_result
from .schema import TOOLS, parse_call, validate_call


def list_tools():
    """Return an MCP-style tools/list result."""
    tools = []
    for name, spec in TOOLS.items():
        props = {k: {"type": "string"} for k in spec["args"]}
        required = [k for k, m in spec["args"].items() if m.get("required")]
        tools.append({
            "name": name,
            "description": spec["description"],
            "inputSchema": {"type": "object", "properties": props, "required": required},
        })
    return {"jsonrpc": "2.0", "id": 1, "result": {"tools": tools}}


def call_tool(name, arguments, api=None):
    """Return an MCP-style tools/call result from a DeskAPI."""
    api = api or DeskAPI()
    parsed = {"tool": name, "args": {k: str(v) for k, v in arguments.items()}, "raw": ""}
    v = validate_call(parsed)
    if not v["ok"]:
        return {"jsonrpc": "2.0", "id": 2, "error": {"code": -32602, "message": ",".join(v["errors"])}}
    try:
        result = api.execute(parsed)
        return {"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": str(result)}]}}
    except ToolError as e:
        return {"jsonrpc": "2.0", "id": 2, "error": {"code": -32000, "message": e.message}}


def handle(message, api=None):
    method = message.get("method")
    if method == "tools/list":
        return list_tools()
    if method == "tools/call":
        params = message.get("params") or {}
        return call_tool(params.get("name"), params.get("arguments") or {}, api=api)
    return {"jsonrpc": "2.0", "id": message.get("id"), "error": {"code": -32601, "message": "unknown method"}}
