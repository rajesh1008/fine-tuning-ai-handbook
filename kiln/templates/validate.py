"""Format validation for a messages-format dataset, before anything is tokenised."""
import json

ROLES = {"system", "user", "assistant", "tool"}

# [listing: validate]
def problems(conv):
    """Return a list of reasons this conversation should not be trained on (empty list = fine)."""
    msgs, out = conv.get("messages"), []
    if not isinstance(msgs, list) or not msgs: return ["no messages"]
    for i, m in enumerate(msgs):
        if m.get("role") not in ROLES: out.append(f"unknown role {m.get('role')!r}")
        c = m.get("content")
        if not isinstance(c, str) or not c.strip():
            if not m.get("tool_calls"): out.append("empty content")
        if m.get("role") == "system" and i != 0: out.append("system not first")
        for tc in m.get("tool_calls") or []:
            try: json.loads(tc["function"]["arguments"]) if isinstance(tc["function"]["arguments"], str) else None
            except (ValueError, KeyError, TypeError): out.append("tool arguments not JSON")
    turns = [m.get("role") for m in msgs if m.get("role") in ("user", "assistant")]
    if any(a == b for a, b in zip(turns, turns[1:])): out.append("two turns in a row from one role")
    if not turns or turns[-1] != "assistant": out.append("does not end with an assistant turn")
    if "<|im_start|>" in json.dumps(msgs) or "<|im_end|>" in json.dumps(msgs): out.append("special token inside content")
    return out
# [/listing]
