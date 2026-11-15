"""Chapter 8: one command that says whether this machine can run the book's labs."""
import importlib, os, platform, shutil, sys
# [listing: check]
def ver(mod):
    try: return importlib.import_module(mod).__version__
    except Exception: return "MISSING"
print("== env ==")
print(f"python {platform.python_version()} on {platform.system()} {platform.machine()}, {os.cpu_count()} CPUs")
for m in ["torch", "transformers", "peft", "trl", "accelerate", "datasets", "sklearn", "numpy"]:
    print(f"  {m:13s} {ver(m)}")
import torch
print(f"  CUDA available {torch.cuda.is_available()}   MPS available {getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available()}")
print(f"  free disk {shutil.disk_usage('/').free / 1e9:.0f} GB   HF cache {os.environ.get('HF_HOME', '~/.cache/huggingface')}")
# [/listing]
mem = [l for l in open("/proc/meminfo")] if os.path.exists("/proc/meminfo") else []
if mem: print(f"  RAM {int(mem[0].split()[1]) / 1e6:.1f} GB")
