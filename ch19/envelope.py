"""Back-of-envelope training memory for a 70B model, and the 14M lab's component bills."""
from common import *
from kiln.peft.qlora import envelope_70b, stored_bytes

print("== envelope-70b ==")
# [listing: envelope]
env = envelope_70b(lora_frac=0.008, seq=2048, batch=1, checkpointing=True)
# [/listing]
print(f"lora_frac {env['lora_frac']}  nf4_bytes_per_param {env['nf4_bytes_per_param']:.4f}")
for name in ("full", "lora", "qlora", "qlora_paged", "galore"):
    p = env[name]
    print(f"{name:12s}  total {p['total']:.2f} GiB  weights {p['weights']:.2f}  grads {p['grads']:.2f}  "
          f"optimiser {p['optimiser']:.2f}  master {p['master']:.2f}  activations {p['activations']:.2f}")

print("== laptop-fit ==")
# Typical memories a reader might actually have.
caps = [("16 GiB laptop GPU (e.g. 4070)", 16),
        ("24 GiB laptop / workstation (4090M, 3090)", 24),
        ("32 GiB unified laptop", 32),
        ("48 GiB workstation (A6000, A6000 Ada)", 48),
        ("64 GiB unified / 2x32", 64),
        ("80 GiB datacentre (A100, H100)", 80)]
for method in ("full", "lora", "qlora", "qlora_paged", "galore"):
    tot = env[method]["total"]
    fits = [label for label, cap in caps if tot <= cap]
    print(f"{method:12s}  {tot:.2f} GiB  fits: {', '.join(fits) if fits else 'none of these, at batch 1 / seq 2048'}")

print("== envelope-70b-short ==")
# A short-context QLoRA run, the kind of thing people actually try on a laptop.
env_s = envelope_70b(lora_frac=0.008, seq=512, batch=1, checkpointing=True)
for name in ("qlora", "qlora_paged"):
    p = env_s[name]
    print(f"{name:12s} seq 512  total {p['total']:.2f} GiB  activations {p['activations']:.2f}")

print("== nf4-accounting ==")
# Show the double-quant saving on a 70B weight tensor, in isolation.
n = int(70e9)
fp32 = n * 4
fp16 = n * 2
nf4 = stored_bytes(n, double=False)
nf4dq = stored_bytes(n, double=True)
print(f"70B weights  fp32 {fp32/1024**3:.2f} GiB  fp16 {fp16/1024**3:.2f} GiB  "
      f"NF4 {nf4/1024**3:.2f} GiB  NF4+DQ {nf4dq/1024**3:.2f} GiB")
print(f"DQ saving versus NF4 with fp32 scales {(nf4-nf4dq)/1024**3:.2f} GiB")
# Also the 14M all-linear slice, so the lab and the envelope share a formula.
n_lin = 6 * (384*128 + 128*128 + 512*128 + 128*512)
print(f"Pythia-14M all-linear elements {n_lin}  NF4+DQ bytes {stored_bytes(n_lin, double=True)}  "
      f"fp32 bytes {n_lin*4}")
