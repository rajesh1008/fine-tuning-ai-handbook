"""Chapter 10: Magpie-style extraction. Give an aligned local model only the template up to the user turn,
and let it write the user's message itself. Runs offline on Qwen2.5-0.5B-Instruct."""
import os, torch, collections
os.environ["HF_HUB_OFFLINE"] = "1"
from transformers import AutoTokenizer, AutoModelForCausalLM
from kiln.synth.filters import diversity, toks
torch.manual_seed(0); torch.set_num_threads(6)
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name); model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
# [listing: magpie]
pre = "<|im_start|>system\nYou are the assistant for a UK veterinary practice. You answer pet owners' messages.<|im_end|>\n<|im_start|>user\n"
ids = tok(pre, return_tensors="pt").input_ids.repeat(40, 1)
with torch.no_grad():
    out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=60, do_sample=True, temperature=1.0, top_p=0.95,
                         eos_token_id=tok.convert_tokens_to_ids("<|im_end|>"), pad_token_id=tok.eos_token_id)
queries = [tok.decode(o[ids.shape[1]:], skip_special_tokens=True).strip() for o in out]
# [/listing]
VET = {"dog", "cat", "pet", "rabbit", "puppy", "kitten", "vet", "vaccine", "vaccination", "appointment", "animal", "my"}
print("== magpie ==")
for q in queries[:5]: print("-", q[:120].replace("\n", " "))
on = [q for q in queries if VET & set(toks(q))]
print(f"on-topic {len(on)}/40; diversity {diversity(queries)}")
