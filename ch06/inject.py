"""Failure injection: a tokeniser and model that disagree. Encode with Qwen2.5's tokenizer, decode with GPT-2's."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoTokenizer
q = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct"); g = AutoTokenizer.from_pretrained("openai-community/gpt2")
# [listing: inject]
s = "Give maropitant 1 mg/kg SC once daily."
ids = q.encode(s)
print("== inject ==")
print("ids       :", ids)
print("Qwen  says:", repr(q.decode(ids)))
print("GPT-2 says:", repr(g.decode([i for i in ids if i < len(g)])))
# [/listing]
