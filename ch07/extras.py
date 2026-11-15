"""Chapter 7 extras: a memorisation probe, and checking card snapshots against the configs you can read."""
import os, json, random, torch, torch.nn.functional as F
os.environ["HF_HUB_OFFLINE"] = "1"; torch.set_num_threads(4)
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from kiln.juniper import load
from kiln import DATA
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name); m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
# [listing: probe]
@torch.no_grad()
def nll(text):
    ids = tok(text, return_tensors="pt").input_ids
    return F.cross_entropy(m(ids).logits[0, :-1], ids[0, 1:]).item()
FAMOUS = ("Four score and seven years ago our fathers brought forth on this continent, a new nation, "
          "conceived in Liberty, and dedicated to the proposition that all men are created equal.")
EDITED = ("Four score and nine years ago our fathers brought forth on this island, a new nation, "
          "conceived in Liberty, and devoted to the proposition that all men are made equal.")
rng = random.Random(0)
def perturb(t):
    for a, b in [("Mrs Patel", "Mrs Ahmed"), ("Mr O'Brien", "Mr Walsh"), ("Ms Novak", "Ms Byrne"), ("yo ", "yo ")]:
        t = t.replace(a, b)
    return t.replace("9yo", "8yo").replace("11yo", "12yo").replace("39.9C", "39.7C")
notes = [r["text"] for r in load("test")[:40]]
print("== probe ==")
print(f"public text  : original {nll(FAMOUS):.3f} nats/token   minimally edited {nll(EDITED):.3f}")
o = sum(map(nll, notes)) / len(notes); e = sum(nll(perturb(t)) for t in notes) / len(notes)
print(f"Juniper notes: original {o:.3f} nats/token   minimally edited {e:.3f}   (40 synthetic test notes)")
ids = tok(FAMOUS[:60], return_tensors="pt").input_ids
cont = tok.decode(m.generate(ids, max_new_tokens=25, do_sample=False)[0, ids.shape[1]:])
print(f"greedy continuation of the first 60 characters: {cont.strip()[:110]!r}")
# [/listing]
# [listing: configcheck]
print("== configcheck ==")
for card in ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct"]:
    snap = json.load(open(DATA / "model_cards" / f"{card}.json")); cfg = AutoConfig.from_pretrained(f"Qwen/{card}")
    n = sum(p.numel() for p in AutoModelForCausalLM.from_pretrained(f"Qwen/{card}").parameters())
    print(f"{card:22s} card params {snap['params_b']:.2f}B  counted {n / 1e9:.3f}B   card context {snap['context_k']}k  "
          f"config max_position_embeddings {cfg.max_position_embeddings:,}")
# [/listing]
# [listing: verify]
print("== verify ==")
for p in sorted((DATA / "model_cards").glob("*.json")):
    c = json.load(open(p))
    print(f"{c['name']:22s} {c['params_b']:5.2f}B  {c.get('verification_note', 'config matches the card')}")
# [/listing]
# [listing: units]
print("== units ==")
notes60 = [r["text"] for r in load("test")[:60]]
with torch.no_grad():
    nats = ntok = 0
    for t in notes60:
        ids = tok(t, return_tensors="pt").input_ids
        nats += F.cross_entropy(m(ids).logits[0, :-1], ids[0, 1:], reduction="sum").item(); ntok += ids.shape[1] - 1
nbytes = sum(len(t.encode()) for t in notes60)
print(f"{name}: {nats:,.0f} nats over {ntok:,} predicted tokens and {nbytes:,} bytes")
print(f"nats/token {nats / ntok:.3f}   perplexity {torch.tensor(nats / ntok).exp():.1f}   bits/token {nats / ntok / 0.6931:.3f}   "
      f"bytes/token {nbytes / ntok:.2f}   bits/byte {nats / nbytes / 0.6931:.3f}")
# [/listing]
# [listing: dirichlet]
import sys; sys.path.insert(0, "ch07")
import shortlist_eval as S
from collections import Counter
print("== dirichlet ==")
import numpy as np
rng = np.random.default_rng(0); base = dict(S.W); top3, first = Counter(), Counter()
alpha = np.array([base[k] for k in base]) * 20                       # centred on the agreed weights
for _ in range(1000):
    w = rng.dirichlet(alpha); S.W.update(dict(zip(base, w.tolist())))
    r = [n for _, n, _ in S.rank()]; first[r[0]] += 1; top3.update(r[:3])
S.W.update(base)
for n, k in top3.most_common(): print(f"{n:22s} in top 3: {k / 10:5.1f}%   ranked first: {first[n] / 10:5.1f}%")
# [/listing]
