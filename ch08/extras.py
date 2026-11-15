"""Chapter 8 extras: prefill versus decode speed on a CPU, the calculator corrected for FP32 adapters, and a run record."""
import os, time, json, hashlib, subprocess, platform, torch
os.environ["HF_HUB_OFFLINE"] = "1"; torch.set_num_threads(4)
from transformers import AutoTokenizer, AutoModelForCausalLM
from kiln.vram import Model, estimate, GB
from kiln import ROOT
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name); m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
# [listing: speed]
@torch.no_grad()
def speed(prompt_len, new=32):
    ids = torch.randint(1000, 20000, (1, prompt_len))
    t0 = time.time(); out = m(ids, use_cache=True); t1 = time.time()
    pkv, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
    for _ in range(new):
        out = m(nxt, past_key_values=pkv, use_cache=True); pkv, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
    t2 = time.time()
    return prompt_len / (t1 - t0), new / (t2 - t1)
speed(64)                                                    # warm-up
print("== speed ==")
for n in (128, 512):
    pre, dec = speed(n)
    print(f"prompt {n:4d} tokens: prefill {pre:7.0f} tokens/s   decode {dec:5.1f} tokens/s   ratio {pre / dec:5.1f}x")
# [/listing]
# [listing: corrected]
def lora_fp32(m_, frac):
    e = estimate(m_, "lora", lora_frac=frac); a = m_.params * frac
    e["weights"] += a * 4 / GB          # the adapters themselves, stored in FP32 by PEFT
    e["grads"] += a * 2 / GB            # their gradients at 4 bytes instead of the assumed 2
    return e
n, frac = 494_032_768, 8_798_208 / 494_032_768
e = lora_fp32(Model("0.5B", n, 24, 896), frac)
print("== corrected ==")
print(f"weights {e['weights']:.3f} GB   grads {e['grads']:.4f} GB   AdamW state {e['optimiser']:.4f} GB   (measured: 0.953 / 0.0328 / 0.0656)")
# [/listing]
# [listing: record]
def sha(path): return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]
try: commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip() or "none"
except Exception: commit = "none"
record = {"code_commit": commit, "base_model": name, "tokenizer_sha": hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()[:12],
          "template_sha": hashlib.sha256((tok.chat_template or "").encode()).hexdigest()[:12],
          "train_data_sha": sha(ROOT / "data" / "juniper_triage_train.jsonl"), "test_data_sha": sha(ROOT / "data" / "juniper_triage_test.jsonl"),
          "torch": torch.__version__, "python": platform.python_version()}
print("== record ==")
for k, v in record.items(): print(f"  {k:15s} {v}")
# [/listing]
