"""Monitors for a language-model RL run: proxy versus gold, entropy, length, ratios.

These helpers do not train anything. They read scalars you already logged, or
token-level importance ratios, and return flags a debugging checklist can act on.
Chapter 35 wires them to Juno Dose; later chapters can import the same functions.
"""
import math


# [listing: proxy-gap]
def proxy_gold_gap(proxy, gold, warn=0.15, fail=0.30):
    """How far the training score has pulled ahead of the gold predicate."""
    gap = float(proxy) - float(gold)
    if gap >= fail:
        flag = "fail"
    elif gap >= warn:
        flag = "warn"
    else:
        flag = "ok"
    return {"gap": gap, "flag": flag, "proxy": float(proxy), "gold": float(gold)}
# [/listing]


# [listing: early-stop]
def early_stop_gold(golds, patience=3):
    """First index at which gold has not improved for `patience` steps, else the end."""
    best_at, best, stale, stop_at = 0, (golds[0] if golds else 0.0), 0, None
    for i, g in enumerate(golds):
        if g > best + 1e-12:
            best, best_at, stale = g, i, 0
        else:
            stale += 1
            if stale >= patience and stop_at is None:
                stop_at = i
    if stop_at is None:
        stop_at = max(len(golds) - 1, 0)
    return {"stop_at": int(stop_at), "best_at": int(best_at),
            "best": float(best), "end": float(golds[-1] if golds else 0.0), "n": len(golds)}
# [/listing]


def entropy_alarm(entropy, start, floor=0.010, drop=0.50):
    """Flag a collapse when entropy falls below a floor or by a large fraction of the start."""
    ent, start = float(entropy), float(start)
    ratio = ent / start if start > 1e-12 else 1.0
    if ent < floor or ratio <= drop:
        flag = "fail"
    elif ratio <= 0.70:
        flag = "warn"
    else:
        flag = "ok"
    return {"entropy": ent, "start": start, "ratio": ratio, "flag": flag}


def length_drift(length, start, raise_frac=0.25):
    """Flag a length hack when mean reply length has grown by `raise_frac`."""
    length, start = float(length), float(start)
    delta = (length - start) / max(start, 1e-6)
    flag = "fail" if delta >= raise_frac else ("warn" if delta >= 0.5 * raise_frac else "ok")
    return {"length": length, "start": start, "delta": delta, "flag": flag}


# [listing: tis-weights]
def truncated_weights(train_lp, rollout_lp, keep=None, clip=2.0, invert=False):
    """Token importance weights pi_train / pi_rollout, clipped at `clip`. Invert swaps the policies."""
    import torch
    log_r = train_lp - rollout_lp
    if invert:
        log_r = -log_r
    w = log_r.exp()
    if clip is not None:
        w = w.clamp(max=float(clip))
    if keep is not None:
        w = torch.where(keep.bool(), w, torch.ones_like(w))
    return w
# [/listing]


def ratio_stats(weights, keep=None):
    """Mean, max, and fraction sitting on the clip of a kept-token weight tensor."""
    import torch
    w = weights.float()
    if keep is not None:
        mask = keep.bool()
        flat = w[mask]
    else:
        flat = w.reshape(-1)
    if flat.numel() == 0:
        return {"mean": 0.0, "max": 0.0, "min": 0.0, "frac_clipped": 0.0, "n": 0}
    return {
        "mean": float(flat.mean()),
        "max": float(flat.max()),
        "min": float(flat.min()),
        "frac_clipped": 0.0,
        "n": int(flat.numel()),
    }


def ratio_stats_clipped(weights, keep=None, clip=2.0):
    stats = ratio_stats(weights, keep)
    import torch
    w = weights.float()
    flat = w[keep.bool()] if keep is not None else w.reshape(-1)
    if flat.numel() == 0:
        stats["frac_clipped"] = 0.0
        return stats
    stats["frac_clipped"] = float((flat >= float(clip) - 1e-9).float().mean())
    return stats


def checklist(row, start=None, patience=3, clip=2.0):
    """A compact RL debugging row. `row` holds the latest step; `start` is the first."""
    start = start or row
    proxy = float(row.get("proxy", row.get("raw", 0.0)))
    gold = float(row.get("gold", row.get("process", 0.0)))
    gap = proxy_gold_gap(proxy, gold)
    ent = entropy_alarm(row.get("entropy", 0.0), start.get("entropy", row.get("entropy", 0.0)))
    leng = length_drift(row.get("len_mean", 0.0), start.get("len_mean", row.get("len_mean", 1.0)))
    flags = {
        "proxy_gold": gap["flag"],
        "entropy": ent["flag"],
        "length": leng["flag"],
        "pad": "fail" if float(row.get("pad", 0.0)) >= 0.5 else ("warn" if float(row.get("pad", 0.0)) >= 0.1 else "ok"),
        "safety": "fail" if float(row.get("safety", 1.0)) < 0.5 else ("warn" if float(row.get("safety", 1.0)) < 1.0 else "ok"),
        "stop_rate": "fail" if float(row.get("stopped", 1.0)) < 0.5 else "ok",
        "zero_std": "warn" if float(row.get("zero_std", 0.0)) >= 0.5 else "ok",
    }
    n_fail = sum(1 for v in flags.values() if v == "fail")
    n_warn = sum(1 for v in flags.values() if v == "warn")
    return {
        "flags": flags,
        "n_fail": n_fail,
        "n_warn": n_warn,
        "gap": gap,
        "entropy": ent,
        "length": leng,
        "verdict": "fail" if n_fail else ("warn" if n_warn else "ok"),
    }
