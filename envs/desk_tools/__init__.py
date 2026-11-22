"""Juniper desk tools: a mock practice-management API and an MCP-shaped registry (Chapter 39)."""
from .schema import TOOLS, parse_call, validate_call, format_call
from .api import DeskAPI, ToolError
from .decode import allowed_bytes, constrained_generate
from .mcp import list_tools, call_tool

__all__ = [
    "TOOLS", "parse_call", "validate_call", "format_call",
    "DeskAPI", "ToolError", "allowed_bytes", "constrained_generate",
    "list_tools", "call_tool",
]
