"""Chapter 7: measure the two locally cached Qwen2.5 sizes on Juniper notes (bits per byte, CPU)."""
import os, time, json, torch, torch.nn.functional as F
os.environ["HF_HUB_OFFLINE"] = "1"; torch.set_num_threads(4)
from transformers import AutoTokenizer, AutoModelForCausalLM
from kiln.juniper import load
from kiln import ROOT
notes = [r["text"] for r in load("test")[:60]]
res = {}
# [listing: bpb]
@torch.no_grad()
def bits_per_byte(name):
    tok = AutoTokenizer.from_pretrained(name); m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    nats = nbytes = 0
    for t in notes:
        ids = tok(t, return_tensors="pt").input_ids
        nats += F.cross_entropy(m(ids).logits[0, :-1], ids[0, 1:], reduction="sum").item()
        nbytes += len(t.encode())
    return nats / nbytes / 0.6931
# [/listing]
print("== bpb ==")
for name in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]:
    t0 = time.time(); res[name] = bits_per_byte(name)
    print(f"{name:28s} bits/byte on 60 Juniper notes {res[name]:.3f}  ({time.time()-t0:.0f}s)")
(ROOT / "ch07" / "bpb.json").write_text(json.dumps(res))
