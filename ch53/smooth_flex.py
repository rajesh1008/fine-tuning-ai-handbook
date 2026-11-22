"""SmoothQuant on Scribe, and a FlexGen-style offload bill plus a memmap load timing."""
import time, os
from common import *
from kiln.quant import apply_smoothquant, collect_act_maxes
from kiln.quant.int8_from_scratch import roundtrip_int


def smoothquant_run(log):
    model, tok = load_merged_scribe()
    train, test = calib_and_eval_rows()
    calib = conversation_ids(tok, train)
    ev = conversation_ids(tok, test)
    probe = probe_text(tok)
    ids = tok(probe, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        ref = model(**ids).logits.float().clone()
    ppl0, _ = perplexity(model, ev)
    log(f"== smooth-ref ==")
    log(f"ppl {ppl0:.4f}")
    maxes = collect_act_maxes(model, calib, pred=lambda n, m: not skip_module(n, SKIP_HEAD))
    # Typical migration, and the two extremes.
    rows = {"fp32": dict(ppl=ppl0)}
    drop(model)
    for alpha, quant_act, tag in (
        (0.5, False, "smooth_a05_w8a16"),
        (0.5, True, "smooth_a05_w8a8"),
        (0.0, True, "smooth_a00_w8a8"),
        (1.0, True, "smooth_a10_w8a8"),
    ):
        model, tok = load_merged_scribe()
        n = apply_smoothquant(model, maxes, alpha=alpha, bits_w=8, bits_a=8,
                              skip=SKIP_HEAD, quant_act=quant_act)
        ppl, _ = perplexity(model, ev)
        gap, gr, agr = logit_gap(model, ref, tok, probe)
        log(f"== {tag} ==")
        log(f"layers {n}  alpha {alpha}  quant_act {int(quant_act)}  ppl {ppl:.4f}  "
            f"logit_max {gap:.6f}  argmax {agr:.4f}")
        rows[tag] = dict(ppl=ppl, layers=n, alpha=alpha, quant_act=quant_act,
                         logit_max=gap, logit_rmse=gr, agree=agr)
        drop(model)
    # Naive W8A8 without SmoothQuant, for the contrast.
    model, tok = load_merged_scribe()
    # Weight-only int8 plus a hook that quantises activations per token, no migration.
    for name, mod in list(iter_linears(model, skip=SKIP_HEAD)):
        rec, _ = roundtrip_int(mod.weight.data, bits=8, symmetric=True, axis=1)
        mod.weight.data.copy_(rec.to(mod.weight.dtype))
    hooks = []
    def hook(m, inp, _out):
        x = inp[0]
        rec, _ = roundtrip_int(x, bits=8, symmetric=True, axis=-1, group=x.shape[-1])
        return rec.to(x.dtype)
    # Can't easily replace Linear.forward with a hook on input without a wrap.
    from kiln.quant.awq_demo import SmoothLinear, _swap
    for name, mod in list(iter_linears(model, skip=SKIP_HEAD)):
        s = torch.ones(mod.in_features, dtype=mod.weight.dtype)
        _swap(model, name, SmoothLinear(mod, s, bits_w=8, bits_a=8, quant_act=True))
    ppl, _ = perplexity(model, ev)
    gap, gr, agr = logit_gap(model, ref, tok, probe)
    log("== naive_w8a8 ==")
    log(f"ppl {ppl:.4f}  logit_max {gap:.6f}  argmax {agr:.4f}")
    rows["naive_w8a8"] = dict(ppl=ppl, logit_max=gap, logit_rmse=gr, agree=agr)
    drop(model)
    return rows


def flexgen_bill(log):
    """Memory envelopes for 7B and 70B, and a layer-by-layer memmap load on this 14M model."""
    def envelope(n_params, hidden, n_layers, seq, bits_w, bits_kv, gpu_gib, cpu_gib, label):
        w = n_params * bits_w / 8
        # KV: 2 * layers * hidden * seq * 2 (fp16 default) * batch=1, then scaled by bits_kv/16
        kv = 2 * n_layers * hidden * seq * 2 * (bits_kv / 16)
        # A working activation of one layer, conservative: 2 * seq * hidden * 2 bytes
        act = 2 * seq * hidden * 2
        total = w + kv + act
        log(f"== envelope {label} ==")
        log(f"weights_gb {w/1e9:.3f}  kv_gb {kv/1e9:.4f}  act_gb {act/1e9:.4f}  "
            f"total_gb {total/1e9:.3f}  gpu_gib {gpu_gib}  cpu_gib {cpu_gib}")
        fit_gpu = total <= gpu_gib * (1024 ** 3)
        fit_gpu_cpu = (w <= (gpu_gib + cpu_gib) * (1024 ** 3)) and (kv + act <= gpu_gib * (1024 ** 3) or True)
        # Offload plan: keep as much weight on the GPU as will leave room for KV+act, rest on CPU, rest on disk.
        gpu_room = gpu_gib * (1024 ** 3) - kv - act
        w_gpu = max(0.0, min(w, gpu_room))
        w_cpu = max(0.0, min(w - w_gpu, cpu_gib * (1024 ** 3)))
        w_disk = max(0.0, w - w_gpu - w_cpu)
        log(f"fit_all_on_gpu {int(fit_gpu)}  offload_gpu_gb {w_gpu/1e9:.3f}  "
            f"offload_cpu_gb {w_cpu/1e9:.3f}  offload_disk_gb {w_disk/1e9:.3f}")
        return dict(weights=w, kv=kv, act=act, total=total, fit_gpu=fit_gpu,
                    w_gpu=w_gpu, w_cpu=w_cpu, w_disk=w_disk)

    rows = {}
    # LLaMA-style rough sizes. 7B: 32 layers, hidden 4096; 70B: 80 layers, hidden 8192.
    for bits in (16, 8, 4):
        rows[f"7b_w{bits}"] = envelope(7e9, 4096, 32, 2048, bits, 16, 24, 64, f"7B W{bits} seq 2048 on 24+64")
        rows[f"70b_w{bits}"] = envelope(70e9, 8192, 80, 2048, bits, 16, 80, 256, f"70B W{bits} seq 2048 on 80+256")
        rows[f"70b_w{bits}_24"] = envelope(70e9, 8192, 80, 2048, bits, 16, 24, 64, f"70B W{bits} seq 2048 on 24+64")

    # Timing: write the merged 14M weights to a memmap and reload layer by layer vs in-RAM copy.
    model, tok = load_merged_scribe()
    tensors = []
    for name, p in model.named_parameters():
        tensors.append((name, p.detach().cpu().contiguous()))
    drop(model)
    path = ROOT / "ch53" / "offload_weights.bin"
    total_bytes = sum(t.numel() * 4 for _, t in tensors)
    mm = np_memmap = __import__("numpy").memmap(path, mode="w+", dtype="float32", shape=(total_bytes // 4,))
    off = 0
    slices = []
    for name, t in tensors:
        n = t.numel()
        mm[off:off + n] = t.reshape(-1).numpy()
        slices.append((name, off, n, tuple(t.shape)))
        off += n
    mm.flush()
    # Sequential disk-backed load.
    t0 = time.perf_counter()
    acc = 0.0
    mm2 = __import__("numpy").memmap(path, mode="r", dtype="float32", shape=(total_bytes // 4,))
    for name, off, n, shape in slices:
        ten = torch.from_numpy(mm2[off:off + n].copy()).view(shape)
        acc += float(ten.sum())
    dt_disk = time.perf_counter() - t0
    # In-RAM copies of the same tensors.
    ram = [t.clone() for _, t in tensors]
    t0 = time.perf_counter()
    acc2 = 0.0
    for t in ram:
        acc2 += float(t.sum())
    dt_ram = time.perf_counter() - t0
    log("== offload-timing ==")
    log(f"weight_bytes {total_bytes}  disk_s {dt_disk:.4f}  ram_s {dt_ram:.4f}  "
        f"ratio {dt_disk / max(dt_ram, 1e-9):.2f}  checksum_ok {int(abs(acc-acc2) < 1e-3)}")
    try:
        os.remove(path)
    except OSError:
        pass
    rows["timing"] = dict(bytes=total_bytes, disk_s=dt_disk, ram_s=dt_ram,
                          ratio=dt_disk / max(dt_ram, 1e-9), checksum_ok=abs(acc - acc2) < 1e-3)
    return rows


def main():
    s = cached("smoothquant", smoothquant_run)
    f = cached("flexgen", flexgen_bill)
    return dict(smooth=s, flex=f)


if __name__ == "__main__":
    main()
