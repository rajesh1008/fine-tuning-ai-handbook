"""Chapter 5 extras: a real config read as architecture, sampling temperature, attention sharpness by layer, and fewer KV heads."""
import os, re, json, math, torch
os.environ["HF_HUB_OFFLINE"] = "1"; torch.set_num_threads(4)
from kiln.wren import Wren, WrenConfig, train, evaluate, encode, decode
from kiln.corpus import train_val_ids
from kiln import ROOT
# [listing: config]
from transformers import AutoConfig, AutoModelForCausalLM
name = "Qwen/Qwen2.5-0.5B-Instruct"
c = AutoConfig.from_pretrained(name)
hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
attn = c.hidden_size * (c.num_attention_heads * hd) * 2 + c.hidden_size * (c.num_key_value_heads * hd) * 2
attn_bias = c.num_attention_heads * hd + 2 * c.num_key_value_heads * hd          # Qwen2 has q/k/v biases
ffn = 3 * c.hidden_size * c.intermediate_size
norms = 2 * c.hidden_size
per_block = attn + attn_bias + ffn + norms
emb = c.vocab_size * c.hidden_size
formula = c.num_hidden_layers * per_block + emb + c.hidden_size + (0 if c.tie_word_embeddings else emb)
actual = sum(p.numel() for p in AutoModelForCausalLM.from_pretrained(name).parameters())
print("== config ==")
print(f"layers {c.num_hidden_layers}  hidden {c.hidden_size}  heads {c.num_attention_heads}/{c.num_key_value_heads} KV  head_dim {hd}  "
      f"ffn {c.intermediate_size}  vocab {c.vocab_size}  tied {c.tie_word_embeddings}")
print(f"parameters from the formula {formula:,}   counted in PyTorch {actual:,}   difference {actual - formula:,}")
print(f"feed-forward share of block parameters {ffn / per_block:.1%}   embedding share of model {emb / actual:.1%}")
print(f"KV cache {2 * c.num_hidden_layers * c.num_key_value_heads * hd * 2:,} bytes/token in bf16")
# [/listing]
ck = torch.load(ROOT / "checkpoints" / "wren_ch05.pt"); m = Wren(WrenConfig(**ck["cfg"])); m.load_state_dict(ck["state"]); m.eval()
# [listing: sampling]
from kiln.juniper import SPECIES
PAT = re.compile(r"(\d+)yo ([A-Z][A-Za-z' ]+?) (dog|cat|rabbit)\b")
def well_formed(note):
    m_ = PAT.search(note)
    return bool(m_) and m_.group(2) in SPECIES[m_.group(3)] and note.endswith(".") and "\ufffd" not in note
print("== sampling ==")
prompt = torch.tensor([encode("\n")])
for temp in (0.0, 0.5, 1.0, 1.5):
    torch.manual_seed(0); notes = []
    for _ in range(20 if temp else 1):
        out = decode(m.generate(prompt, 126, temperature=temp)[0].tolist())
        notes.append(out.split("\n")[1].strip() if out.count("\n") >= 2 else "(no complete note)")
    ok = sum(well_formed(n) for n in notes)
    print(f"temperature {temp}: well-formed {ok}/{len(notes)}  distinct {len(set(notes))}/{len(notes)}  e.g. {notes[-1][:70]!r}")
# [/listing]
# [listing: entropy]
ids = torch.tensor([encode("Pt: 9yo Labrador dog; vomiting; not eating; since this morning; temp 39.9C. Owner Mrs Patel.")])
with torch.no_grad(): m(ids)
print("== entropy ==")
for i, b in enumerate(m.blocks):
    A = b.att.last_att[0]                                      # heads x T x T
    H = -(A.clamp_min(1e-12) * A.clamp_min(1e-12).log()).sum(-1)[:, 20:].mean().item()
    U = sum(math.log(t + 1) for t in range(20, ids.shape[1])) / (ids.shape[1] - 20)
    print(f"layer {i + 1}: mean attention entropy {H:.2f} nats  (uniform attention over the visible bytes: {U:.2f})")
# [/listing]
# [listing: layerdrop]
class Skip(torch.nn.Module):
    def forward(self, x, pos, cache=None): return x           # the residual stream passes straight through
_, va_ids = train_val_ids(4000)
print("== layerdrop ==")
print(f"all 4 blocks: val loss {evaluate(m, va_ids):.3f} nats/byte")
for i in range(len(m.blocks)):
    kept = m.blocks[i]; m.blocks[i] = Skip()
    with torch.no_grad(): l = evaluate(m, va_ids)
    m.blocks[i] = kept
    print(f"block {i + 1} removed: val loss {l:.3f}")
# [/listing]
# [listing: lengthgen]
import kiln.wren as kw
def per_position_loss(model, ids, T, n=8, seed=5):
    g = torch.Generator().manual_seed(seed); x, y = kw.batches(ids, T, n, g)
    with torch.no_grad(): l = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="none").view(n, T)
    return l.mean(0)
import torch.nn.functional as F
_, va_ids = train_val_ids(4000)
print("== lengthgen ==")
plain = per_position_loss(m, va_ids, 512)
orig_rope = kw.rope
kw.rope = lambda x, pos: orig_rope(x, pos.float() / 4)        # position interpolation: squeeze 512 positions into 128
interp = per_position_loss(m, va_ids, 512)
kw.rope = orig_rope
tr_ids, _ = train_val_ids(4000)
def stretched(rope_fn):                                           # fine-tune a 512-context copy for 60 steps under rope_fn
    kw.rope = rope_fn; torch.manual_seed(0)
    long = Wren(WrenConfig(**{**ck["cfg"], "ctx": 512})); long.load_state_dict(m.state_dict())
    train(long, tr_ids, steps=60, bs=8, lr=1e-3, log_every=60, log=lambda s: None)
    long.eval(); out = per_position_loss(long, va_ids, 512); kw.rope = orig_rope
    return out
def by_part(x, pos, s=4.0, ctx=128):                              # YaRN-style: stretch only pairs slower than the context
    d = x.shape[-1]; i = torch.arange(0, d, 2).float()
    inv = 1.0 / (10000 ** (i / d)); wavelength = 2 * math.pi / inv
    inv = torch.where(wavelength > ctx, inv / s, inv)
    ang = pos[:, None].float() * inv[None, :]; cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)
kw.rope = by_part; part0 = per_position_loss(m, va_ids, 512); kw.rope = orig_rope
tuned = stretched(lambda x, pos: orig_rope(x, pos.float() / 4))
part = stretched(by_part)
print("                   no change  all /4  all /4 +60 steps  slow pairs /4  slow /4 +60 steps")
for lo, hi in ((0, 128), (128, 256), (256, 512)):
    print(f"positions {lo:3d}-{hi - 1:3d}   {plain[lo:hi].mean():6.3f}  {interp[lo:hi].mean():6.3f}  {tuned[lo:hi].mean():13.3f}"
          f"  {part0[lo:hi].mean():13.3f}  {part[lo:hi].mean():13.3f}")
# [/listing]
# [listing: sinks]
g = torch.Generator().manual_seed(11); xs, _ = kw.batches(va_ids, 128, 16, g)
with torch.no_grad():
    h = m.emb(xs); pos = torch.arange(128); norms = [h.pow(2).mean(-1).sqrt().mean().item()]
    for b in m.blocks:
        h = b(h, pos); norms.append(h.pow(2).mean(-1).sqrt().mean().item())
print("== sinks ==")
uniform = sum(1 / (t + 1) for t in range(64, 128)) / 64
for i, b in enumerate(m.blocks):
    first = b.att.last_att[:, :, 64:, 0].mean().item()           # weight on byte 0 from queries 64-127
    peak = b.att.last_att[:, :, 64:, :].max(-1).values.mean().item()
    print(f"layer {i + 1}: weight on the first byte {first:.3f} (uniform {uniform:.3f})   mean largest weight {peak:.3f}")
print("residual-stream RMS: " + "  ".join(f"{'emb' if i == 0 else 'after block ' + str(i)} {n:.2f}" for i, n in enumerate(norms)))
# [/listing]
# [listing: kvheads]
tr, va = train_val_ids(4000)
print("== kvheads ==")
for kvh in (4, 2, 1):
    torch.manual_seed(0); w = Wren(WrenConfig(n_kv_head=kvh))
    train(w, tr, steps=200, bs=32, lr=3e-3, log_every=200, log=lambda s: None)
    print(f"KV heads {kvh}: params {w.n_params():,}  KV bytes/token {2 * 4 * kvh * 32 * 4:,}  val loss after 200 steps {evaluate(w, va):.3f}")
# [/listing]
