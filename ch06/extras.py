"""Chapter 6 extras: a tokeniser audit on Qwen2.5, dose formats, and three languages."""
import os, hashlib
os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoTokenizer
from kiln.juniper import load
q = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct"); g = AutoTokenizer.from_pretrained("openai-community/gpt2")
# [listing: audit]
print("== audit ==")
print(f"vocab {len(q):,}  pad {q.pad_token!r}  eos {q.eos_token!r}  bos {q.bos_token!r}")
notes = [r["text"] for r in load("train") + load("dev") + load("test")]
bad = [t for t in notes if q.decode(q.encode(t)) != t]
print(f"round-trip exact on {len(notes) - len(bad)}/{len(notes)} notes")
for s in ["0.5 mg/kg", " 0.5 mg/kg", "0,5 mg/kg", "0.5mg/kg", "nought point five milligrams per kilogram"]:
    print(f"{s!r:45s} {len(q.encode(s)):2d} tokens  {q.tokenize(s)}")
tpl = q.chat_template or ""
print(f"chat template sha256 {hashlib.sha256(tpl.encode()).hexdigest()[:16]}  tokenizer sha256 "
      f"{hashlib.sha256(q.backend_tokenizer.to_str().encode()).hexdigest()[:16]}")
# [/listing]
# [listing: languages]
SENT = {"English": "The dog is not eating and has been vomiting since yesterday.",
        "Welsh": "Nid yw'r ci yn bwyta ac mae wedi bod yn chwydu ers ddoe.",
        "Polish": "Pies nie je i wymiotuje od wczoraj."}
print("== languages ==")
for lang, s in SENT.items():
    nb = len(s.encode())
    print(f"{lang:8s} {nb:3d} bytes  GPT-2 {len(g.encode(s)):3d} tokens ({nb / len(g.encode(s)):.2f} bytes/token)  "
          f"Qwen2.5 {len(q.encode(s)):3d} tokens ({nb / len(q.encode(s)):.2f} bytes/token)")
# [/listing]
# [listing: toybpe]
from collections import Counter
words = Counter({"low": 5, "lower": 2, "newest": 6, "widest": 3})        # the classic toy corpus
corpus = {tuple(w) + ("_",): n for w, n in words.items()}               # "_" marks the end of a word
print("== toybpe ==")
for step in range(6):
    pairs = Counter()
    for sym, n in corpus.items():
        for a, b in zip(sym, sym[1:]): pairs[a, b] += n
    (a, b), n = pairs.most_common(1)[0]
    new = {}
    for sym, c in corpus.items():
        out, i = [], 0
        while i < len(sym):
            if i < len(sym) - 1 and sym[i] == a and sym[i + 1] == b: out.append(a + b); i += 2
            else: out.append(sym[i]); i += 1
        new[tuple(out)] = c
    corpus = new
    print(f"merge {step + 1}: {a!r} + {b!r} (seen {n} times) -> " + "  ".join(" ".join(s) for s in corpus))
# [/listing]
# [listing: numbers]
print("== numbers ==")
for s in [" 7", " 42", " 1234567", " 12.5", " 2026", " 0.05"]:
    print(f"{s!r:12s} GPT-2 {g.tokenize(s)}   Qwen2.5 {q.tokenize(s)}")
# [/listing]
# [listing: neighbours]
import torch
from transformers import AutoModelForCausalLM
E = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct").get_input_embeddings().weight.detach().float()
En = torch.nn.functional.normalize(E, dim=-1)
print("== neighbours ==")
for w in [" dog", " vomiting", " Monday", " kidney"]:
    i = q.encode(w); assert len(i) == 1, w
    sims = En @ En[i[0]]; top = sims.topk(6).indices.tolist()[1:]
    print(f"{w!r:12s} -> " + ", ".join(f"{q.decode([t])!r} {sims[t]:.2f}" for t in top))
norms = E.norm(dim=-1); used = norms[:q.convert_tokens_to_ids("<|endoftext|>")]; tail = norms[len(q):]
print(f"embedding rows {E.shape[0]:,} (tokenizer has {len(q):,})   mean norm of ordinary tokens {used.mean():.3f}   "
      f"of the {E.shape[0] - len(q)} padding rows beyond the tokenizer {tail.mean():.3f}")
low = used.argsort()[:5].tolist()
print("five smallest-norm token rows: " + ", ".join(f"{q.decode([t])!r} {norms[t]:.3f}" for t in low))
# [/listing]
