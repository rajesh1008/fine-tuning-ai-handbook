"""Chapter 5: linear probes on Wren's residual stream. Which layer knows the triage class?"""
import torch
torch.set_num_threads(4)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from kiln.wren import Wren, WrenConfig, encode
from kiln.juniper import load
from kiln import ROOT, plots
ck = torch.load(ROOT / "checkpoints" / "wren_ch05.pt"); m = Wren(WrenConfig(**ck["cfg"])); m.load_state_dict(ck["state"]); m.eval()
# [listing: probe]
@torch.no_grad()
def states(rows):
    out = [[] for _ in range(m.c.n_layer + 1)]
    for r in rows:
        ids = torch.tensor([encode(r["text"])[: m.c.ctx]])
        _, hs = m(ids, hidden=True)
        out[0].append(m.emb(ids)[0].mean(0)); [out[i + 1].append(h[0].mean(0)) for i, h in enumerate(hs)]
    return [torch.stack(o).numpy() for o in out]
tr, te = load("train")[:1200], load("test")
Str, Ste = states(tr), states(te)
print("== probe ==")
scores = []
for layer, (a, b) in enumerate(zip(Str, Ste)):
    clf = LogisticRegression(max_iter=3000).fit(a, [r["label"] for r in tr])
    scores.append(f1_score([r["label"] for r in te], clf.predict(b), average="macro"))
    print(f"layer {layer} ({'embeddings' if layer == 0 else 'after block ' + str(layer)}): probe macro-F1 {scores[-1]:.3f}")
# [/listing]
f, ax = plots.fig(6, 3.6)
ax.plot(range(len(scores)), scores, **plots.STYLES[0]); ax.set_xticks(range(len(scores)))
ax.set_xlabel("residual stream after layer (0 = embeddings)"); ax.set_ylabel("probe macro-F1")
print("figure", plots.save(f, 5, "probe").name)
# attention map of the last layer for one note
ids = torch.tensor([encode("Pt: 7yo cat; not eating; pale gums.")])
with torch.no_grad(): m(ids)
A = m.blocks[-1].att.last_att[0, 0].numpy()
f, ax = plots.fig(5, 5)
ax.imshow(A, cmap="Greys"); ax.grid(False)
lab = list("Pt: 7yo cat; not eating; pale gums.")
ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, fontsize=6); ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab, fontsize=6)
ax.set_xlabel("key byte"); ax.set_ylabel("query byte")
print("figure", plots.save(f, 5, "attention_map").name)
