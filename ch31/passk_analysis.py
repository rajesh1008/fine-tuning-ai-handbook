"""pass@k on the held-out Dose split, plus a sigmoid fit of pass@1 against iteration."""
import math
import random

import torch

from common import (
    INJECT_NAME, ONE_NAME, RANDOM_NAME, RLVR_NAME, SEED, SFT_NAME, SPURIOUS_NAME,
    TONE_NAME, cached, generate_replies, load_wren,
)
from envs.dose_env import make_splits
from kiln.rewards.verifiers.dose import verify_dose


CKPTS = {
    "sft": SFT_NAME,
    "rlvr": RLVR_NAME,
    "spurious": SPURIOUS_NAME,
    "random": RANDOM_NAME,
    "tone_rm": TONE_NAME,
    "one_example": ONE_NAME,
    "inject": INJECT_NAME,
}


def pass_at_k(n, c, k):
    """Unbiased pass@k estimator: 1 - C(n-c, k) / C(n, k), or 0 if n-c < k is false-safe."""
    if k > n or c <= 0:
        return 0.0 if c <= 0 else 1.0
    if n - c < k:
        return 1.0
    # 1 - prod_{i=0}^{k-1} (n-c-i)/(n-i)
    prod = 1.0
    for i in range(k):
        prod *= (n - c - i) / (n - i)
    return 1.0 - prod


def sigmoid(x, L, U, k, x0):
    return L + (U - L) / (1.0 + math.exp(-k * (x - x0)))


def fit_sigmoid(xs, ys, steps=400, lr=0.05):
    """A tiny CPU fit of y = L + (U-L)/(1+exp(-k(x-x0))), for the ScaleRL-style plot."""
    xs = torch.tensor(xs, dtype=torch.float32)
    ys = torch.tensor(ys, dtype=torch.float32)
    L = torch.tensor(float(ys.min()), requires_grad=False)
    U = torch.nn.Parameter(ys.max().clamp(min=L + 0.05))
    k = torch.nn.Parameter(torch.tensor(0.3))
    x0 = torch.nn.Parameter(xs.mean())
    opt = torch.optim.Adam([U, k, x0], lr=lr)
    last = 0.0
    for _ in range(steps):
        pred = L + (U - L) / (1 + torch.exp(-k * (xs - x0)))
        loss = ((pred - ys) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(loss)
    return {"L": float(L), "U": float(U.detach()), "k": float(k.detach()),
            "x0": float(x0.detach()), "mse": last}


def sample_rows(model, rows, n=8, seed=SEED):
    torch.manual_seed(seed)
    random.seed(seed)
    # n samples per prompt at temperature 1.0
    prompts = [r["prompt"] for r in rows]
    bags = [[] for _ in rows]
    for _ in range(n):
        replies, _, _ = generate_replies(model, prompts, temperature=1.0)
        for i, (row, reply) in enumerate(zip(rows, replies)):
            r, _ = verify_dose(row, reply)
            bags[i].append(float(r))
    return bags


def summarise(bags, ks=(1, 2, 4, 8)):
    n = len(bags[0]) if bags else 0
    out = {}
    for k in ks:
        if k > n:
            continue
        vals = []
        for bag in bags:
            c = int(sum(1 for x in bag if x >= 1.0 - 1e-9) if bag and max(bag) <= 1 else sum(bag))
            # rewards are 0/1
            c = int(round(sum(bag)))
            vals.append(pass_at_k(n, c, k))
        out[f"pass@{k}"] = sum(vals) / max(len(vals), 1)
    out["n_samples"] = n
    out["n_prompts"] = len(bags)
    return out


def main():
    def run(log):
        _, test = make_splits(seed=31)
        packed = {}
        from pathlib import Path
        from common import CK
        for label, name in CKPTS.items():
            if not (CK / f"{name}.pt").exists():
                log(f"passk skip {label}  missing {name}.pt")
                continue
            model = load_wren(name)
            bags = sample_rows(model, test, n=8, seed=31)
            summ = summarise(bags)
            packed[label] = summ
            log(f"passk {label}  " + "  ".join(f"{k} {v:.3f}" for k, v in summ.items() if k.startswith("pass")))
        # Sigmoid on the default RLVR training trace, using the logged true (verifier) batch mean as a proxy,
        # and the greedy test pass@1 at the end as the last point.
        from common import results
        traces = (results().get("rlvr") or {}).get("value", {}).get("traces") or []
        fit = None
        if traces:
            xs = [row["iter"] for row in traces]
            ys = [row["true"] for row in traces]
            fit = fit_sigmoid(xs, ys)
            log(f"sigmoid  L {fit['L']:.3f}  U {fit['U']:.3f}  k {fit['k']:.3f}  "
                f"x0 {fit['x0']:.2f}  mse {fit['mse']:.5f}")
        return {"passk": packed, "sigmoid": fit}

    cached("passk", run)


if __name__ == "__main__":
    main()
