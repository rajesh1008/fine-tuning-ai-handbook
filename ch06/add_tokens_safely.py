"""Chapter 6: extend Wren's byte vocabulary with drug-name tokens and initialise them well."""
import torch, re, torch.nn.functional as F
torch.set_num_threads(4)
from kiln.wren import Wren, WrenConfig, encode
from kiln.juniper import DRUGS, make_notes
from kiln import ROOT
ck = torch.load(ROOT / "checkpoints" / "wren_ch05.pt")
NEW = {d: 256 + i for i, d in enumerate(DRUGS)}
def enc(s):
    out, i = [], 0
    for m in re.finditer("|".join(map(re.escape, DRUGS)), s):
        out += encode(s[i:m.start()]) + [NEW[m.group()]]; i = m.end()
    return out + encode(s[i:])
texts = [r["text"] for r in make_notes(3000, seed=77) if "currently on" in r["text"]][:300]
@torch.no_grad()
def bits_per_byte(m, texts):
    nats = nbytes = 0
    for t in texts:
        ids = torch.tensor([enc(t)[:128]]); lg = m(ids[:, :-1])
        nats += F.cross_entropy(lg[0], ids[0, 1:], reduction="sum").item(); nbytes += len(t.encode())
    return nats / nbytes / 0.6931
# [listing: extend]
def extended(init):
    torch.manual_seed(0)
    m = Wren(WrenConfig(**{**ck["cfg"], "vocab": 256 + len(NEW)})); sd = dict(ck["state"])
    old = sd["emb.weight"]; new = torch.empty(len(NEW), old.shape[1])
    for d, i in NEW.items():
        if init == "mean of pieces": new[i - 256] = old[encode(" " + d)].mean(0)
        elif init == "small random": new[i - 256].normal_(0, 0.02)
        else: new[i - 256].normal_(0, 1.0)                    # nn.Embedding's default
    sd["emb.weight"] = torch.cat([old, new]); m.load_state_dict(sd); return m.eval()
# [/listing]
if __name__ == "__main__":
    base = Wren(WrenConfig(**ck["cfg"])); base.load_state_dict(ck["state"]); base.eval()
    print("== extend ==")
    print(f"{'original bytes only':22s} {sum(len(encode(t)) for t in texts)/len(texts):5.1f} tokens/note  (bits/byte not comparable: different tokens)")
    for init in ("mean of pieces", "small random", "default N(0,1)"):
        m = extended(init)
        print(f"{init:22s} {sum(len(enc(t)) for t in texts)/len(texts):5.1f} tokens/note  bits/byte before any training {bits_per_byte(m, texts):.3f}")
