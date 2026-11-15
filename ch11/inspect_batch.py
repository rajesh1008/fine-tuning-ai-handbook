"""Chapter 11: print exactly what a training step will see. For a Qwen-rendered conversation, the
trained tokens are shown in [brackets]; for a packed Wren row, each token's document, position and
whether it is graded."""
import os, sys, warnings
os.environ.setdefault("HF_HUB_OFFLINE", "1"); warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import transformers; transformers.logging.set_verbosity_error()
from transformers import AutoTokenizer
from kiln.juniper import load
from kiln.templates.render import render_with_spans
from kiln.templates.mask_check import labels_from_spans, IGNORE
from kiln.templates import wren_sft as W
from convs import conversations

# [listing: inspect]
def show(tok, ids, labels):
    """Decode token by token; wrap each run of trained tokens in [ ]."""
    out, inside = [], False
    for i, l in zip(ids, labels):
        if (l != IGNORE) != inside: out.append("[" if not inside else "]"); inside = not inside
        out.append(tok.decode([i]))
    return "".join(out + (["]"] if inside else []))
# [/listing]

print("== inspect ==")
qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
c = conversations(200, system="You are the front desk assistant for Juniper Veterinary Group.")[3]
text, spans = render_with_spans(c)
print(show(qwen, *labels_from_spans(qwen, text, spans)))

print("== packed-row ==")
items = W.make(load("train")[:3])
X, Y, P, D = W.packed_batch([items[:2]], 512, doc_mask=True)
n = int((D[0] >= 0).sum()); name = {W.TURN: "<T>", W.EOS: "<E>"}
cells = [f"{name.get(int(t), chr(int(t)) if 32 <= int(t) < 127 else '?')}" for t in X[0, :n]]
for lo in (items[0][1] - 9, len(items[0][0]) - 8):        # where the reply starts; where document 0 ends
    seg = range(lo, lo + 13)
    print("token ", " ".join(f"{cells[k]:>3s}" for k in seg))
    print("doc   ", " ".join(f"{int(D[0, k]):>3d}" for k in seg))
    print("pos   ", " ".join(f"{int(P[0, k]):>3d}" for k in seg))
    print("graded", " ".join(f"{'yes' if int(Y[0, k]) != IGNORE else '-':>3s}" for k in seg))
    print()
