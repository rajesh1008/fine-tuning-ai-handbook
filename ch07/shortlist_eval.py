"""Chapter 7: gates first, then weighted scores. The shortlist for Juno."""
import json
from kiln import DATA, ROOT, plots
from kiln.vram import Model, estimate
from kiln.scoreboard import Scoreboard
cards = [json.load(open(p)) for p in sorted((DATA / "model_cards").glob("*.json"))]
# [listing: gates]
GPU_GB = 24
def gates(c):
    m = Model(c["name"], c["params_b"] * 1e9, 32, 3072)
    fits = estimate(m, "qlora", seq=4096, batch=1)["total"] <= GPU_GB
    return {"commercial licence": c["commercial"], f"QLoRA fits {GPU_GB} GB": fits, "context >= 32k": c["context_k"] >= 32}
# [/listing]
# [listing: score]
W = {"speed": 0.30, "capacity": 0.30, "openness": 0.10, "recency": 0.15, "base variant": 0.15}
def score(c):
    return {"speed": min(1, 4.0 / c["active_b"]),             # Chapter 1 sized serving for ~4B active
            "capacity": min(1, c["active_b"] / 4.0),          # below ~4B, capacity falls off
            "openness": 1.0 if c["open_data"] else 0.5,       # open training data helps audits
            "recency": 1.0 if c["released"] >= "2025-01" else 0.6,
            "base variant": 1.0 if {"base", "pt"} & set(c["variants"]) else 0.5}
# [/listing]
def rank(use_gates=True):
    rows = []
    for c in cards:
        g = gates(c)
        if use_gates and not all(g.values()): continue
        s = score(c); rows.append((sum(W[k] * v for k, v in s.items()), c["name"], [k for k, v in g.items() if not v]))
    return sorted(rows, reverse=True)
if __name__ == "__main__":
    print("== gated ==")
    for c in cards:
        bad = [k for k, v in gates(c).items() if not v]
        if bad: print(f"excluded {c['name']:24s} fails: {', '.join(bad)}")
    print("== shortlist ==")
    for s, n, _ in rank()[:6]: print(f"{s:.3f}  {n}")
    p = ROOT / "ch07" / "bpb.json"
    if p.exists():
        bpb = json.loads(p.read_text())
        f, ax = plots.fig(6, 3.6)
        xs = [0.49, 1.5]; ax.plot(xs, list(bpb.values()), **plots.STYLES[0])
        for x, (k, v) in zip(xs, bpb.items()): ax.annotate(k.split("/")[1].replace("-Instruct", ""), (x, v), textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.set_xscale("log"); ax.set_xlabel("parameters (billions, log)"); ax.set_ylabel("bits per byte on Juniper notes")
        print("figure", plots.save(f, 7, "size_vs_bpb").name)
        Scoreboard().record(7, "juniper_bpb_qwen25_1.5b", round(bpb["Qwen/Qwen2.5-1.5B-Instruct"], 3), "bits/byte", "60 test notes, no fine-tuning")
