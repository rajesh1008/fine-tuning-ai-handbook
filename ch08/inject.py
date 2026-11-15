"""Failure injection: a VRAM estimate that forgets the optimiser."""
from kiln.vram import MODELS, estimate
# [listing: inject]
m = MODELS[1]                                      # 4B
good = estimate(m, "full")["total"]; bad = estimate(m, "full", optimiser=False)["total"]
print("== inject ==")
print(f"4B full fine-tune: with AdamW state {good:.1f} GB, forgetting it {bad:.1f} GB (short by {good - bad:.1f} GB)")
print(f"fits a 48 GB card? estimate says {bad <= 48}, reality says {good <= 48}")
# [/listing]
