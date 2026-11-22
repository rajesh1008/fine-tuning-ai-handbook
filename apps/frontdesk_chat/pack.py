"""Compact Wren chat packing. Context is 128 bytes, so the window is memory plus one turn."""

PREFIX = "FD 3d. ABSTAIN.\n"


def pack(mem, user, answer=None, reserve=48, ctx=128, use_prefix=True):
    """Build a Wren prompt (and optional training string) that fits in `ctx` bytes."""
    mem = mem or {}
    m = "M:{},{},{}".format(mem.get("name") or "-", mem.get("pet") or "-", mem.get("site") or "-")
    user = (user or "").replace("\n", " ").strip()
    ans = None if answer is None else answer.strip()
    head = PREFIX if use_prefix else ""
    prefix = f"{head}{m}\nU:"
    # leave room for '\nA:' and the reserved answer budget
    ans_bytes = len(ans.encode("utf-8")) + 1 if ans is not None else reserve
    budget = ctx - ans_bytes - len(prefix.encode("utf-8")) - 3  # 3 = "\nA:"
    if budget < 8:
        budget = 8
    # [listing: pack-core]
    ub = user.encode("utf-8")
    if len(ub) > budget:
        user = ub[-budget:].decode("utf-8", "ignore")
    s = f"{prefix}{user}\nA:"
    if ans is not None:
        s = s + " " + ans
        # last-resort crop: keep the end (the answer)
        raw = s.encode("utf-8")
        if len(raw) > ctx:
            s = raw[-ctx:].decode("utf-8", "ignore")
    return s
    # [/listing]
