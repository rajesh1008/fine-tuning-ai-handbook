"""The pretrained base model before any fine-tuning, prompted with the Scribe template."""
from common import *

def f(log):
    model, tok = sft.load(BASE)
    log(f"{BASE}: {sum(p.numel() for p in model.parameters()):,} parameters")
    s, outs = evaluate(model, tok, log)
    log("sample: " + repr(outs[0][0][:160]))
    return {"score": s}
print("== base =="); cached("base", f)

def g(log):
    # [listing: inspect]
    model, tok = sft.load(BASE)
    row = sft.tokenise(tok, scribe.messages(TRAIN[0]))
    graded = [t for t, m in zip(row["input_ids"], row["completion_mask"]) if m]
    log(f"tokens {len(row['input_ids'])}, graded {len(graded)}")
    log("graded text: " + repr(tok.decode(graded)))
    # [/listing]
    return len(graded)
print("== inspect =="); cached("inspect", g)
