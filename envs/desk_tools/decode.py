"""A byte-level constraint for CALL lines, used as a decoding mask on Wren."""
from __future__ import annotations

import torch

from .schema import TOOLS

CALL = "CALL "
TOOLS_SORTED = sorted(TOOLS)
KEYS = {name: list(spec["args"]) for name, spec in TOOLS.items()}
VAL = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")


# [listing: allowed-bytes]
def _prefix_bytes(options, already):
    """Allowed next bytes given a partial string and a set of full options."""
    allow = set()
    for opt in options:
        if opt.startswith(already):
            rest = opt[len(already):]
            allow.add(rest[0] if rest else " ")
        elif already.startswith(opt):
            pass
    return allow
# [/listing]


def allowed_bytes(prefix):
    """Return the set of single-character strings that may legally follow `prefix`.

    The grammar is: optional 'A: ABSTAIN\\n', or 'CALL <tool> <k>=<v> ...\\n'.
    """
    line = prefix.split("\n")[-1]
    if line == "" or line == "A":
        return set("AC") if line == "" else set(":")
    if line.startswith("A:"):
        rest = "A: ABSTAIN"
        if rest.startswith(line) and line != rest:
            return set(rest[len(line)])
        return set("\n")
    if not line.startswith("C") and not line.startswith("CALL"):
        return set("\n")
    if len(line) < len(CALL):
        return set(CALL[len(line)])
    body = line[len(CALL):]
    if " " not in body and "=" not in body:
        allow = _prefix_bytes(TOOLS_SORTED, body)
        if body in TOOLS:
            allow.add(" ")
        return allow or set("\n")
    tool = body.split(" ", 1)[0]
    if tool not in TOOLS:
        return set("\n")
    tail = body[len(tool):]
    if tail in ("", " "):
        return _prefix_bytes(KEYS[tool], "") if tail == " " else set(" ")
    bits = tail.strip().split()
    seen = {b.split("=", 1)[0] for b in bits if "=" in b}
    remain = [k for k in KEYS[tool] if k not in seen]
    if tail.endswith(" "):
        return (_prefix_bytes(remain, "") if remain else set("\n"))
    last = bits[-1]
    if "=" not in last:
        allow = _prefix_bytes(KEYS[tool], last)
        if last in KEYS[tool]:
            allow.add("=")
        return allow or set("\n")
    key, val = last.split("=", 1)
    if val == "":
        return set(VAL)
    # Mid-value: keep typing, or end the argument (and the call, if complete).
    allow = set(VAL) | set(" ")
    if not remain:
        allow.add("\n")
    else:
        allow.add(" ")
    return allow


@torch.no_grad()
def constrained_generate(model, prompt, n=48, encode=None, decode_fn=None):
    """Greedy generate from `prompt`, masking logits with allowed_bytes."""
    from kiln.wren import decode as wdecode, encode as wencode
    encode = encode or wencode
    decode_fn = decode_fn or wdecode
    ids = torch.tensor([encode(prompt)], dtype=torch.long)
    room = model.c.ctx - 2
    if ids.shape[1] > room:
        ids = ids[:, -room:]
    text = prompt
    for _ in range(n):
        if ids.shape[1] >= model.c.ctx - 1:
            break
        logits = model(ids)[:, -1]
        allow = allowed_bytes(text)
        if not allow:
            break
        mask = torch.full_like(logits, float("-inf"))
        for ch in allow:
            for b in encode(ch):
                if b < mask.shape[-1]:
                    mask[0, b] = logits[0, b]
        nxt = mask.argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], 1)
        text += decode_fn(nxt[0].tolist())
        if text.endswith("\n"):
            break
    gen = text[len(prompt):]
    return gen.split("\n")[0].strip(), gen
