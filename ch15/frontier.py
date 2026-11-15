"""How far does prompting a large hosted model get on Scribe, with three worked examples and no training?
Uses xAI if XAI_API_KEY is set, otherwise a local ollama model; replies are cached in ch15/."""
import sys
from common import *
from kiln import hosted

def f(log, be, n=32):
    # [listing: few-shot]
    shots = [m for e in TRAIN[:3] for m in scribe.messages(e)[1:]]
    grades = []
    for e in TEST[:n]:
        msgs = [scribe.messages(e)[0], *shots, scribe.messages(e, False)[1]]
        reply = hosted.chat(msgs, be, ROOT / "ch15" / "frontier_cache.json")
        grades.append(scribe.grade(reply, e["record"]))
    # [/listing]
    s = scribe.summarise(grades)
    log(f"{be['model']}, 3-shot, {n} test dictations")
    log("  ".join(f"{k} {v}" for k, v in s.items()))
    return {"model": be["model"], "score": s}

be = hosted.backend(sys.argv[1] if len(sys.argv) > 1 else "qwen2.5:3b-instruct")
key = "frontier_xai" if "x.ai" in be["url"] or "frontier_xai" in results() else "frontier_local"
print("== frontier =="); cached(key, lambda log: f(log, be))
