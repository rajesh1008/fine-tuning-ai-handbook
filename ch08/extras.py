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
clean = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!*/OUTPUT.txt", ":!figures", ":!scoreboard.json"], capture_output=True, text=True, cwd=ROOT).stdout.strip() == ""
record = {"code_commit": commit, "tree_clean": clean, "base_model": name, "tokenizer_sha": hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()[:12],
          "template_sha": hashlib.sha256((tok.chat_template or "").encode()).hexdigest()[:12],
          "train_data_sha": sha(ROOT / "data" / "juniper_triage_train.jsonl"), "test_data_sha": sha(ROOT / "data" / "juniper_triage_test.jsonl"),
          "torch": torch.__version__, "python": platform.python_version()}
print("== record ==")
for k, v in record.items(): print(f"  {k:15s} {v}")
# [/listing]
# [listing: activations]
def saved_bytes_and_time(checkpointing, seq=256):
    if checkpointing: m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else: m.gradient_checkpointing_disable()
    m.train(); total = [0]
    params = {p.data_ptr() for p in m.parameters()}            # weights saved for backward cost nothing extra
    def pack(t):
        if t.data_ptr() not in params: total[0] += t.numel() * t.element_size()
        return t
    ids = torch.randint(1000, 20000, (1, seq)); t0 = time.time()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = m(ids, labels=ids).loss
    fwd = total[0]; loss.backward(); m.zero_grad(set_to_none=True); m.eval()
    return fwd, time.time() - t0
print("== activations ==")
saved_bytes_and_time(False, 64)                              # warm-up
for ck in (False, True):
    b, t = saved_bytes_and_time(ck)
    print(f"gradient checkpointing {'on ' if ck else 'off'}: tensors saved for backward {b / 2**20:7.1f} MiB   forward+backward {t:.2f}s  (seq 256, FP32)")
m.gradient_checkpointing_disable()
# [/listing]
# [listing: dtypes]
print("== dtypes ==")
n = sum(p.numel() for p in m.parameters())
print(f"{n:,} parameters: FP32 {n * 4 / 2**30:.2f} GiB   BF16/FP16 {n * 2 / 2**30:.2f} GiB   4-bit {n / 2 / 2**30:.2f} GiB (plus scales)")
stats = {dt: [[], 0.0, 0] for dt in (torch.bfloat16, torch.float16)}; tiny = big = 0
g = torch.Generator().manual_seed(0)
for p in m.parameters():                                      # one tensor at a time, to keep memory small
    w = p.detach().flatten(); w = w[w != 0]
    tiny += (w.abs() < 6.1e-5).sum().item(); big = max(big, w.abs().max().item())
    for dt, st in stats.items():
        r = (w.to(dt).float() - w).abs() / w.abs()
        st[0].append(r[torch.randint(len(r), (min(len(r), 20000),), generator=g)]); st[1] = max(st[1], r.max().item())
        st[2] += (w.to(dt) == 0).sum().item()
for dt, (sample, worst, zeros) in stats.items():
    print(f"{str(dt).split('.')[1]:9s} median relative rounding error {torch.cat(sample).median():.1e}   worst {worst:.1e}   weights that become zero {zeros:,}")
print(f"largest |weight| {big:.2f}   weights below FP16's smallest normal number (6.1e-5): {tiny / n:.2%}")
# [/listing]
# [listing: determinism]
from kiln.wren import Wren, WrenConfig, train as wtrain
from kiln.corpus import train_val_ids
tr, _ = train_val_ids(4000)
def run(threads, seed_init=True):
    torch.set_num_threads(threads)
    if seed_init: torch.manual_seed(0)                       # the model's initial weights come from the global RNG
    else: torch.seed()                                       # what a fresh process without a seed would get
    w = Wren(WrenConfig())
    h = wtrain(w, tr, steps=30, bs=8, lr=3e-3, seed=0, log_every=30, log=lambda s: None)
    return h[-1][1], torch.cat([p.detach().flatten() for p in w.parameters()])
print("== determinism ==")
a, pa = run(4); b, pb = run(4); c, pc = run(1); d, pd = run(4, seed_init=False)
print(f"seeded, 4 threads, twice      : final loss {a:.6f} vs {b:.6f}   largest weight difference {(pa - pb).abs().max():.1e}")
print(f"seeded, 4 threads vs 1 thread : final loss {a:.6f} vs {c:.6f}   largest weight difference {(pa - pc).abs().max():.1e}")
print(f"initialisation not seeded     : final loss {a:.6f} vs {d:.6f}   largest weight difference {(pa - pd).abs().max():.1e}")
torch.set_num_threads(4)
# [/listing]
# [listing: profile]
from torch.profiler import profile as tprofile, ProfilerActivity
m.train(); ids = torch.randint(1000, 20000, (1, 256))
with tprofile(activities=[ProfilerActivity.CPU]) as prof:
    m(ids, labels=ids).loss.backward()
m.zero_grad(set_to_none=True); m.eval()
ev = sorted(prof.key_averages(), key=lambda e: e.self_cpu_time_total, reverse=True)
total = sum(e.self_cpu_time_total for e in ev)
print("== profile ==")
for e in ev[:6]: print(f"{e.key[:34]:34s} {e.self_cpu_time_total / total:6.1%} of CPU time   calls {e.count:5d}")
mm = sum(e.self_cpu_time_total for e in ev if e.key in ("aten::mm", "aten::addmm", "aten::bmm", "aten::matmul"))
print(f"matrix multiplications together: {mm / total:.1%}")
# [/listing]
