from kiln.vram import MODELS, estimate
m = MODELS[2]
print("== try1: sequence length (8B QLoRA) ==")
for s in (1024, 4096, 16384): print(s, round(estimate(m, "qlora", seq=s)["total"], 1))
print("== try2: gradient checkpointing off (8B QLoRA, seq 4096) ==")
print(round(estimate(m, "qlora", seq=4096, checkpointing=False)["total"], 1))
print("== try3: LoRA rank as trainable fraction (8B LoRA) ==")
for f in (0.001, 0.005, 0.02): print(f, round(estimate(m, "lora", lora_frac=f)["total"], 1))
