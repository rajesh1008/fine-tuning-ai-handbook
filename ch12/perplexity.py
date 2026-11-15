"""Perplexity tells you about text, not about the task: base vs instruct Qwen2.5-0.5B on Juniper notes."""
import math, os, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1")
torch.set_num_threads(2)
from transformers import AutoModelForCausalLM, AutoTokenizer
from build_jvb import load_jvb

notes = [i["input"] for i in load_jvb()["items"] if i["section"] == "triage"][:30]
shuffled = [" ".join(sorted(n.split())) for n in notes]
print("== perplexity ==")
# [listing: ppl]
@torch.no_grad()
def perplexity(tok, model, texts):
    """exp(mean negative log-likelihood per token) over all tokens of all texts."""
    nll = n = 0
    for t in texts:
        ids = tok(t, return_tensors="pt").input_ids
        out = model(ids, labels=ids)
        nll += out.loss.item() * (ids.shape[1] - 1); n += ids.shape[1] - 1
    return math.exp(nll / n)
# [/listing]
for name in ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"):
    tok = AutoTokenizer.from_pretrained(name); m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    print(f"{name:28s} notes {perplexity(tok, m, notes):7.2f}   word-shuffled notes {perplexity(tok, m, shuffled):7.2f}")
