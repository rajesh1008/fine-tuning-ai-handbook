"""Integer maps: absmax, zero-point, symmetry, per-channel and group size."""
from common import *
from kiln.quant.int8_from_scratch import dequant_int, int_params, quant_int, roundtrip_int


def unit_maps(log):
    torch.manual_seed(0)
    # Shifted, so a symmetric map wastes a bin on the empty side.
    x = torch.randn(64, 128) * 0.4 + 0.7
    log("== unit-maps ==")
    log(f"tensor mean {x.mean():.4f}  min {x.min():.4f}  max {x.max():.4f}")
    rows = {}
    cfgs = [
        ("int8_sym_tensor", dict(bits=8, symmetric=True, axis=None, group=None)),
        ("int8_asy_tensor", dict(bits=8, symmetric=False, axis=None, group=None)),
        ("int8_sym_channel", dict(bits=8, symmetric=True, axis=1, group=None)),
        ("int8_asy_channel", dict(bits=8, symmetric=False, axis=1, group=None)),
        ("int8_sym_g32", dict(bits=8, symmetric=True, axis=1, group=32)),
        ("int8_sym_g128", dict(bits=8, symmetric=True, axis=1, group=128)),
        ("int4_sym_tensor", dict(bits=4, symmetric=True, axis=None, group=None)),
        ("int4_asy_tensor", dict(bits=4, symmetric=False, axis=None, group=None)),
        ("int4_sym_channel", dict(bits=4, symmetric=True, axis=1, group=None)),
        ("int4_asy_channel", dict(bits=4, symmetric=False, axis=1, group=None)),
        ("int4_sym_g32", dict(bits=4, symmetric=True, axis=1, group=32)),
        ("int4_sym_g64", dict(bits=4, symmetric=True, axis=1, group=64)),
        ("int4_sym_g128", dict(bits=4, symmetric=True, axis=1, group=128)),
        ("int4_asy_g64", dict(bits=4, symmetric=False, axis=1, group=64)),
    ]
    for name, kw in cfgs:
        rec, nbytes = roundtrip_int(x, **kw)
        tensor_report(name, x, rec, nbytes, log)
        rows[name] = dict(rmse=rmse(x, rec), max_abs=max_abs(x, rec), bytes=int(nbytes))
    # The injected failure, on the same shifted tensor.
    rec_b, _ = roundtrip_int(x, bits=4, symmetric=False, axis=1, group=64, broken=True)
    tensor_report("int4_asy_g64_broken", x, rec_b, rows["int4_asy_g64"]["bytes"], log)
    rows["int4_asy_g64_broken"] = dict(rmse=rmse(x, rec_b), max_abs=max_abs(x, rec_b))
    return rows


def group_sweep(log):
    torch.manual_seed(1)
    # A slice of a real Scribe body weight, once the merged model is in memory.
    model, tok = load_merged_scribe()
    W = None
    for name, mod in iter_linears(model, skip=()):
        if "dense_h_to_4h" in name:
            W = mod.weight.data.cpu().clone()
            picked = name
            break
    drop(model)
    log("== group-sweep ==")
    log(f"weight {picked}  shape {tuple(W.shape)}  mean {W.mean():.5f}  std {W.std():.5f}")
    rows = {}
    for bits in (8, 4):
        for g in (16, 32, 64, 128, 256, W.shape[1]):
            rec, nbytes = roundtrip_int(W, bits=bits, symmetric=True, axis=1, group=g)
            tag = f"w{bits}_g{g}"
            tensor_report(tag, W, rec, nbytes, log)
            rows[tag] = dict(rmse=rmse(W, rec), max_abs=max_abs(W, rec), bytes=int(nbytes),
                             bits=bits, group=int(g))
    return dict(weight=picked, shape=list(W.shape), rows=rows)


def main():
    u = cached("int_maps", unit_maps)
    g = cached("int_group_sweep", group_sweep)
    return dict(unit=u, sweep=g)


if __name__ == "__main__":
    main()
