"""Chapter 8 lab: check the calculator against bytes PyTorch actually allocates, on a real 0.5B model (CPU)."""
import os, torch
os.environ["HF_HUB_OFFLINE"] = "1"; torch.set_num_threads(4)
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from kiln.vram import Model, estimate, GB
from kiln.scoreboard import Scoreboard
def nbytes(ts): return sum(t.numel() * t.element_size() for t in ts)
# [listing: measure]
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.bfloat16)
n = sum(p.numel() for p in m.parameters())
lora = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
trainable = [p for p in lora.parameters() if p.requires_grad]
opt = torch.optim.AdamW(trainable, lr=1e-4)
x = torch.randint(0, 1000, (1, 64)); lora(input_ids=x, labels=x).loss.backward(); opt.step()
state = [t for s in opt.state.values() for t in s.values() if torch.is_tensor(t) and t.dim() > 0]
# [/listing]
print("== measured ==")
print(f"params {n:,}   trainable LoRA params {sum(p.numel() for p in trainable):,} ({sum(p.numel() for p in trainable)/n:.2%})")
print(f"weights {nbytes(m.parameters())/GB:.3f} GB   grads {nbytes([p.grad for p in trainable])/GB:.4f} GB   AdamW state {nbytes(state)/GB:.4f} GB")
est = estimate(Model("0.5B", n, 24, 896), "lora", lora_frac=sum(p.numel() for p in trainable) / n)
print("== estimated ==")
print(f"weights {est['weights']:.3f} GB   grads {est['grads']:.4f} GB   AdamW state {est['optimiser']:.4f} GB")
Scoreboard().record(8, "lora_r16_trainable_frac_qwen0.5b", round(sum(p.numel() for p in trainable) / n, 4), "fraction", "all-linear targets")
