"""Chapter 11: Wren learns Juniper's three triage replies under different loss masks and batching.
Every run gets the same number of optimiser steps; the test set is always real, held-out notes."""
import json, random, sys, time
sys.stdout.reconfigure(line_buffering=True)
import torch
from kiln.juniper import load
from kiln.templates import wren_sft as W
from kiln.templates.packing import pack, waste
from kiln import plots

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 800
BS, CTX = 16, 256                     # padded rows: one conversation each
BS_PACK, CTX_PACK = 8, 512            # packed rows: the same 4,096 token slots per step
torch.set_num_threads(2)
train, test = W.make(load("train")), W.make(load("test"))
lens = [len(ids) for ids, _, _ in train]

print("== waste ==")
print(f"{len(train)} conversations, mean length {sum(lens) / len(lens):.0f} tokens, longest {max(lens)}")
for ctx in (256, 512, 1024, 2048):
    print(f"context {ctx:5d}: padding wastes {waste(lens, ctx, packed=False):5.1%} of slots, packing {waste(lens, ctx, packed=True):5.1%}")

def padded(response_only=True, mask_by_id=False):
    g = random.Random(0)
    return lambda s: W.padded_batch(g.sample(train, BS), CTX, response_only=response_only, mask_by_id=mask_by_id)

ROWS = [[train[i] for i in row] for row in pack(lens, CTX_PACK)]
def packed(doc_mask=True):
    g = random.Random(0)
    return lambda s: W.packed_batch(g.sample(ROWS, BS_PACK), CTX_PACK, doc_mask=doc_mask)

# [listing: runs]
RUNS = {"padded, full-sequence loss": padded(response_only=False),
        "padded, response-only loss": padded(),
        "packed, document mask": packed(doc_mask=True),
        "packed, no document mask": packed(doc_mask=False),
        "padded, pad = EOS, masked by id": padded(mask_by_id=True)}
results, models = {}, {}
print("== runs ==")
for name, mk in RUNS.items():
    m = W.new_model(CTX_PACK if name.startswith("packed") else CTX); info = W.train(m, mk, STEPS)
    acc, stop, L = W.reply_eval(m, test)
    results[name] = dict(info, acc=acc, stop=stop, length=L); models[name] = m
    print(f"{name:34s} label acc {acc:.3f}  stopped {stop:5.1%}  mean reply {L:5.1f} tokens  "
          f"real tokens seen {info['real_tokens']:7d}  {info['seconds']:4.0f}s")
# [/listing]
json.dump(results, open("ch11/wren_results.json", "w"), indent=1)

# [listing: leak-probe]
print("== leak ==")
a, b = train[0], train[1]
for doc_mask in (True, False):
    X, Y, P, D = W.packed_batch([[a, b]], CTX_PACK, doc_mask=doc_mask)
    m = W.new_model(CTX_PACK); emb = m.emb(X).detach().requires_grad_(True)
    logits = W.forward(m, X, P, D, x=emb)
    nb = len(a[0]) - 1; yb = Y.clone(); yb[:, :nb] = W.IGNORE   # loss on the second conversation only
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), yb.flatten(), ignore_index=W.IGNORE).backward()
    print(f"document mask {'on ' if doc_mask else 'off'}: gradient reaching the first conversation's tokens {emb.grad[0, :nb].abs().sum():.2e}")
# [/listing]

# [listing: context-probe]
print("== context ==")
def after_other(item, other):
    ids, s, lab = item; o = other[0]
    return (o + ids, len(o) + s, lab)
r = random.Random(1); pairs = [(t, r.choice([x for x in train if x[2] != t[2]])) for t in test[:100]]
for name in ("packed, document mask", "packed, no document mask"):
    m = models[name]; alone = W.reply_eval(m, [t for t, _ in pairs])[0]
    joined = [after_other(t, o) for t, o in pairs]
    with_ctx = W.reply_eval(m, joined)[0]
    print(f"{name:26s} accuracy alone {alone:.2f}, after an unrelated conversation in the same context {with_ctx:.2f}")
# [/listing]

# [listing: waste-plot]
f, ax = plots.fig(6, 3.4)
ctxs = [256, 384, 512, 768, 1024, 1536, 2048]
for i, packed_ in enumerate((False, True)):
    ax.plot(ctxs, [100 * waste(lens, c, packed=packed_) for c in ctxs], label="packed" if packed_ else "padded", **plots.STYLES[i])
ax.set_xlabel("row length (tokens)"); ax.set_ylabel("padding (% of token slots)"); ax.legend()
print("figure", plots.save(f, 11, "waste").name)
# [/listing]
