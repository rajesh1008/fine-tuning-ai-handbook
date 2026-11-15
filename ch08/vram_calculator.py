"""Chapter 8: estimated training and serving memory for four model sizes."""
from kiln.vram import MODELS, estimate, serving
from kiln import plots
# [listing: table]
print("== training ==")
print(f"{'model':5s} {'full bf16':>10s} {'LoRA bf16':>10s} {'QLoRA nf4':>10s}   (GB, seq 2048, batch 1, checkpointing)")
rows = {}
for m in MODELS:
    rows[m.name] = [estimate(m, k)["total"] for k in ("full", "lora", "qlora")]
    print(f"{m.name:5s} " + " ".join(f"{v:10.1f}" for v in rows[m.name]))
# [/listing]
# [listing: breakdown]
print("== breakdown-4B-full ==")
for k, v in estimate(MODELS[1], "full").items(): print(f"  {k:12s} {v:6.1f} GB")
# [/listing]
print("== serving ==")
for m in MODELS:
    s = serving(m); print(f"{m.name:5s} weights {s['weights']:5.1f} GB  KV cache (8 users x 8k) {s['kv_cache']:5.1f} GB  total {s['total']:5.1f} GB")
f, ax = plots.fig(6.5, 4)
w = 0.27
for i, lab in enumerate(["full fine-tune (bf16 + AdamW)", "LoRA (bf16 base)", "QLoRA (4-bit base)"]):
    ax.bar([j + i * w for j in range(4)], [rows[m.name][i] for m in MODELS], w, label=lab, color=plots.PALETTE[i], edgecolor="0.2", hatch=plots.HATCH[i])
for gb, name in [(24, "24 GB consumer card"), (80, "80 GB data-centre card")]:
    ax.axhline(gb, color=plots.PALETTE[3], ls=":"); ax.text(-0.3, gb * 1.05, name, fontsize=8)
ax.set_yscale("log"); ax.set_xticks([j + w for j in range(4)]); ax.set_xticklabels([m.name for m in MODELS])
ax.set_ylabel("estimated GB (log)"); ax.legend(frameon=False, fontsize=8)
print("figure", plots.save(f, 8, "vram").name)
