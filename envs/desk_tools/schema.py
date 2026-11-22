"""Tool schemas and a one-line CALL parser for Wren's short context.

The on-the-wire format is:

    CALL <tool> <key>=<value> [<key>=<value> ...]

It is stricter than free JSON and short enough to sit in a 320-byte window
together with a question, a tool result and a final answer.
"""
from __future__ import annotations

import re
from copy import deepcopy

# [listing: tool-schema]
def tool_spec(description, *required):
    """One tool: a description and required string arguments."""
    args = {k: {"type": "str", "required": True} for k in required}
    return {"description": description, "args": args}
# [/listing]


TOOLS = {
    "code_lookup": tool_spec("Look up a Juniper house code.", "name"),
    "taper_get": tool_spec("Return the current Leeds prednisolone taper.", "topic"),
    "handbook_search": tool_spec("Search the current Juniper handbook.", "q"),
    "slot_book": tool_spec("Book an appointment slot by house code and day.", "code", "day"),
    "staff_oncall": tool_spec("Name the on-call surgeon at a site.", "site"),
}

_CALL = re.compile(r"^CALL\s+(\S+)(.*)$")
_ARG = re.compile(r"(\S+)=(\S+)")
_TOKEN = re.compile(r"^[A-Za-z0-9_+\-]+$")


def format_call(tool, args):
    parts = " ".join(f"{k}={v}" for k, v in args.items())
    return f"CALL {tool} {parts}".strip()


# [listing: parse-call]
def parse_call(text):
    """Parse a CALL line into (tool, args) or return None if it is not a call."""
    line = (text or "").strip().split("\n")[0].strip()
    m = _CALL.match(line)
    if not m:
        return None
    tool, rest = m.group(1), m.group(2) or ""
    args = {k: v for k, v in _ARG.findall(rest)}
    return {"tool": tool, "args": args, "raw": line}
# [/listing]


def validate_call(parsed):
    """Return a dict with ok, errors, and a normalised call, against TOOLS."""
    errors = []
    if not parsed:
        return {"ok": False, "errors": ["not_a_call"], "call": None}
    tool, args = parsed["tool"], dict(parsed["args"])
    if tool not in TOOLS:
        return {"ok": False, "errors": [f"unknown_tool:{tool}"], "call": parsed}
    spec = TOOLS[tool]["args"]
    for key, meta in spec.items():
        if meta.get("required") and key not in args:
            errors.append(f"missing:{key}")
        elif key in args and not _TOKEN.match(str(args[key])):
            errors.append(f"bad_value:{key}")
    for key in args:
        if key not in spec:
            errors.append(f"unexpected:{key}")
    return {"ok": not errors, "errors": errors, "call": parsed}
