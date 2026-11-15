"""Chapter 2: the prompted baseline, a real 0.5B instruct model on CPU, scored by label log-prob."""
import sys, time, json, torch
torch.set_num_threads(4)
from kiln import llm, ROOT
from common import test, f1, LABELS

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
# [listing: prompts]
ZERO = ("You are a veterinary triage assistant for a UK practice. Classify the phone note as "
        "routine, urgent or emergency. Answer with one word.")
FEW = ZERO + ("\nExamples:\nPt: 3yo Labrador dog; booster vaccination due. -> routine\n"
              "Mrs Patel called: 9yo Ragdoll cat, straining to urinate, for the last hour. -> emergency\n"
              "4yo Bengal cat presented with coughing, for two days, temp 39.9C. -> urgent")
# [/listing]
tok, model = llm.load()
res = {}
for name, system in [("zero-shot", ZERO), ("few-shot", FEW)]:
    t0, preds = time.time(), []
    for r in test[:N]:
        s = llm.label_logprobs(tok, model, system, r["text"], LABELS)
        preds.append(max(s, key=s.get))
    res[name] = (f1([r["label"] for r in test[:N]], preds), (time.time() - t0) / N, preds)
print(f"== prompted (Qwen2.5-0.5B-Instruct, CPU, n={N}) ==")
for k, (score, sec, preds) in res.items():
    dist = {l: preds.count(l) for l in LABELS}
    print(f"{k:9s} macro-F1 {score:.3f}  {sec:.1f}s/note  predicted {dist}")
(ROOT / "ch02" / "prompted_results.json").write_text(json.dumps({k: v[0] for k, v in res.items()}))
