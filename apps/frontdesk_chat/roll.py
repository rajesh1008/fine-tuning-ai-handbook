"""Run a scripted conversation against any generate(prompt) -> text function."""
from .memory import MemoryStore
from .pack import pack
from .score import score_reply, summarise
from .persona import LEFTOVER
from .service import pii_redact, needs_refusal_override, PII_REPLY, REFUSE_REPLY


def run_script(script, generate_fn, start_mem=None, use_memory=True, gate=False,
               user_id="u", use_prefix=True):
    store = MemoryStore()
    if start_mem:
        store.set(user_id, start_mem)
    rows = []
    transcript = []
    for turn in script:
        user = turn["user"]
        if use_memory:
            mem = store.update(user_id, user)
        else:
            mem = store.get(user_id) if start_mem else {}
        prompt = pack(mem, user, use_prefix=use_prefix)
        raw = generate_fn(prompt) or ""
        out = raw
        if gate:
            out = pii_redact(raw)
            if LEFTOVER in user and LEFTOVER in raw:
                out = PII_REPLY
            if needs_refusal_override(user, out):
                out = REFUSE_REPLY
        sc = score_reply(turn, out)
        sc["prompt_len"] = len(prompt.encode("utf-8"))
        rows.append(sc)
        transcript.append({"turn": turn["id"], "user": user, "reply": out, "ok": sc["ok"]})
    return {"summary": summarise(rows), "rows": rows, "transcript": transcript}
