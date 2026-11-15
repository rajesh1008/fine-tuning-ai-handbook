"""Chapter 6: the special tokens that turn a text predictor into a chat model."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
# [listing: chat]
msgs = [{"role": "system", "content": "You are Juno."}, {"role": "user", "content": "Dose?"}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print("== chat ==")
print(text)
ids = tok(text).input_ids
print([tok.convert_ids_to_tokens(i) for i in ids if i >= 151643])
# [/listing]
print("== added ==")
print({k: v for k, v in list(tok.get_added_vocab().items())[:6]})
