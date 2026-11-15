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
