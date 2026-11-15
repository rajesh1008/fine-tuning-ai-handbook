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
# [listing: kvheads]
tr, va = train_val_ids(4000)
print("== kvheads ==")
for kvh in (4, 2, 1):
    torch.manual_seed(0); w = Wren(WrenConfig(n_kv_head=kvh))
    train(w, tr, steps=200, bs=32, lr=3e-3, log_every=200, log=lambda s: None)
    print(f"KV heads {kvh}: params {w.n_params():,}  KV bytes/token {2 * 4 * kvh * 32 * 4:,}  val loss after 200 steps {evaluate(w, va):.3f}")
# [/listing]
