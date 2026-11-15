"""Chapter 6: token fertility (tokens per word) of three tokenisers on clinical vocabulary."""
import os, pickle, re
os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoTokenizer
from kiln.juniper import DRUGS, SPECIES, load
from kiln import plots
from kiln.scoreboard import Scoreboard
bpe = pickle.load(open("/tmp/bpe_ch06.pkl", "rb"))
toks = {"GPT-2 (50k, 2019 web text)": AutoTokenizer.from_pretrained("openai-community/gpt2"),
        "Qwen2.5 (151k, multilingual)": AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")}
# [listing: fertility]
def fertility(encode, words):
    return sum(len(encode(" " + w)) for w in words) / sum(len(w.split()) for w in words)
sets = {"drug names": DRUGS, "breeds": sorted({b for v in SPECIES.values() for b in v}),
        "everyday words": ["the", "owner", "called", "morning", "garden", "breathing", "family", "week"],
        "doses": ["0.02 mg/kg", "12.5 mg/kg", "1.0 mg/kg", "8.0 mg/kg"]}
enc = {k: (lambda t: lambda s: t.encode(s, add_special_tokens=False))(t) for k, t in toks.items()}
enc["Juniper BPE (656, notes only)"] = bpe.encode
print("== fertility ==")
table = {}
for name, e in enc.items():
    table[name] = {k: fertility(e, v) for k, v in sets.items()}
    print(f"{name:30s} " + "  ".join(f"{k} {v:.2f}" for k, v in table[name].items()))
# [/listing]
print("== splits ==")
for name, e in list(toks.items()):
    print(f"{name:30s} {e.tokenize(' meloxicam')}  {e.tokenize(' robenacoxib')}")
print(f"{'Juniper BPE':30s} {bpe.pieces(' meloxicam')}  {bpe.pieces(' robenacoxib')}")
notes = " ".join(r["text"] for r in load("test")[:200])
print("== corpus ==")
for name, e in enc.items():
    print(f"{name:30s} tokens per note {len(e(notes)) / 200:.1f}")
Scoreboard().record(6, "fertility_drugs_qwen25", round(table["Qwen2.5 (151k, multilingual)"]["drug names"], 2), "tokens/word", "")
f, ax = plots.fig(6.5, 4)
w = 0.25
for i, (name, row) in enumerate(table.items()):
    ax.bar([j + i * w for j in range(len(row))], list(row.values()), w, label=name, color=plots.PALETTE[i], edgecolor="0.2", hatch=plots.HATCH[i])
ax.set_xticks([j + w for j in range(len(sets))]); ax.set_xticklabels(list(sets)); ax.set_ylabel("tokens per word"); ax.legend(frameon=False, fontsize=8)
print("figure", plots.save(f, 6, "fertility").name)
