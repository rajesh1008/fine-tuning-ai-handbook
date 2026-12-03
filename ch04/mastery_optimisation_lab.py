"""Chapter 4 Definitive Mastery Laboratory: Initialisation Variance, AdamW Dynamics,
Gradient Noise Scale, Backprop Verification & Mixed-Precision Arithmetic.

Track 1 (CPU / Laptop, pure NumPy + SciPy + scikit-learn). Preserves all historical
``ch04/`` scripts and ``ch04/OUTPUT.txt`` untouched while verifying:

1. Variance-preserving initialisation across 20 layers: Xavier (1/sqrt(n)) vs. He/Kaiming
   (sqrt(2/n)) for ReLU and tanh activations (He et al., 2015).
2. Exact analytical vs. central finite-difference backprop verification on a 2-layer MLP
   with cross-entropy loss (< 1e-8 max absolute error).
3. Coupled L2-Adam vs. decoupled AdamW on an anisotropic quadratic: proves mathematically
   and numerically that L2-Adam applies unequal effective decay across curvature scales
   whereas AdamW applies uniform multiplicative decay (Loshchilov & Hutter, 2017).
4. Gradient noise scale B_noise = tr(Sigma) / ||G||^2 (McCandlish et al., 2018) measured
   during training of a deterministic-hash 2-layer MLP on Juniper's triage dataset
   (monitored strictly on dev, evaluated once on locked test).
5. Mixed-precision update swamping in BF16/FP16 vs. FP32 master weights, plus FP16
   gradient underflow rescued by loss scaling (Micikevicius et al., 2018).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, recall_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "corrected-implementations") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "corrected-implementations"))

from ch04_corrected import (  # noqa: E402
    adam_step,
    deterministic_hashed_features,
    round_to_bf16,
    stable_hash_bucket,
)
from kiln.juniper import LABELS, load  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Xavier vs. Kaiming/He variance propagation across 20 ReLU layers
# ---------------------------------------------------------------------------
def verify_init_variance() -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(0)
    n_samples, width, depth = 512, 256, 20
    x0 = rng.normal(0.0, 1.0, size=(n_samples, width))

    results: dict[str, dict[str, float]] = {}
    configs = [
        ("relu_xavier_1_over_sqrt_n", "relu", 1.0 / math.sqrt(width)),
        ("relu_kaiming_sqrt_2_over_n", "relu", math.sqrt(2.0 / width)),
        ("tanh_xavier_1_over_sqrt_n", "tanh", 1.0 / math.sqrt(width)),
    ]
    for name, act, std in configs:
        r = np.random.default_rng(42)
        x = x0.copy()
        stds = {}
        for layer in range(1, depth + 1):
            W = r.normal(0.0, std, size=(width, width))
            z = x @ W
            x = np.maximum(0.0, z) if act == "relu" else np.tanh(z)
            if layer in (1, 5, 10, 20):
                stds[f"layer_{layer}_std"] = float(np.std(x))
        results[name] = stds

    # Xavier on ReLU collapses exponentially (2^(-L/2)); Kaiming stays O(1)
    assert results["relu_xavier_1_over_sqrt_n"]["layer_20_std"] < 0.01
    assert 0.3 < results["relu_kaiming_sqrt_2_over_n"]["layer_20_std"] < 1.5
    return results


# ---------------------------------------------------------------------------
# 2. Exact 2-layer MLP backpropagation vs. central finite differences
# ---------------------------------------------------------------------------
def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def mlp_loss_and_grads(
    W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray, X: np.ndarray, y: np.ndarray
) -> tuple[float, dict[str, np.ndarray]]:
    n = X.shape[0]
    h_pre = X @ W1 + b1
    h = np.tanh(h_pre)
    logits = h @ W2 + b2
    probs = softmax(logits)
    one_hot = np.eye(W2.shape[1], dtype=np.float64)[y]

    z_max = logits.max(axis=1)
    lse = z_max + np.log(np.sum(np.exp(logits - z_max[:, None]), axis=1))
    loss = float(np.mean(lse - logits[np.arange(n), y]))

    dlogits = (probs - one_hot) / n
    dW2 = h.T @ dlogits
    db2 = dlogits.sum(axis=0)
    dh = dlogits @ W2.T
    dh_pre = dh * (1.0 - h * h)
    dW1 = X.T @ dh_pre
    db1 = dh_pre.sum(axis=0)
    return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


def verify_mlp_backprop() -> dict[str, float]:
    rng = np.random.default_rng(11)
    X = rng.normal(0.0, 1.0, (16, 6))
    y = rng.integers(0, 3, size=16)
    params = {
        "W1": rng.normal(0.0, 0.4, (6, 5)),
        "b1": rng.normal(0.0, 0.1, (5,)),
        "W2": rng.normal(0.0, 0.4, (5, 3)),
        "b2": rng.normal(0.0, 0.1, (3,)),
    }
    loss, grads = mlp_loss_and_grads(params["W1"], params["b1"], params["W2"], params["b2"], X, y)
    eps = 1e-6
    max_err = 0.0
    for key, arr in params.items():
        flat = arr.reshape(-1)
        g_flat = grads[key].reshape(-1)
        for idx in range(flat.size):
            orig = flat[idx]
            flat[idx] = orig + eps
            lp, _ = mlp_loss_and_grads(params["W1"], params["b1"], params["W2"], params["b2"], X, y)
            flat[idx] = orig - eps
            lm, _ = mlp_loss_and_grads(params["W1"], params["b1"], params["W2"], params["b2"], X, y)
            flat[idx] = orig
            num = (lp - lm) / (2.0 * eps)
            max_err = max(max_err, abs(num - g_flat[idx]))
    assert max_err < 1e-8
    return {"loss": loss, "max_abs_grad_error": float(max_err)}


# ---------------------------------------------------------------------------
# 3. Coupled L2-Adam vs. decoupled AdamW on anisotropic quadratic
# ---------------------------------------------------------------------------
def verify_adamw_vs_l2_adam() -> dict[str, float]:
    # Loss f(w) = 0.5 * (100 * w0^2 + 1 * w1^2) -> coordinate 0 has 100x larger gradient scale
    # Measure pure decay ratio when true task gradient is zero vs. anisotropic constant gradient
    scale = np.array([100.0, 1.0], dtype=np.float64)
    lr, wd = 0.05, 0.2

    def run(decoupled: bool) -> dict[str, float]:
        w = np.array([1.0, 1.0], dtype=np.float64)
        m = np.zeros(2, dtype=np.float64)
        v = np.zeros(2, dtype=np.float64)
        # Constant non-zero task gradient g_task = [100, 1] scaled by curvature, plus weight decay
        # Compare decay effect against wd=0 baseline after 100 steps
        w_nwd = w.copy(); m_n = m.copy(); v_n = v.copy()
        for step in range(1, 101):
            g = scale * w
            g_n = scale * w_nwd
            w, m, v = adam_step(w, g, m, v, step, lr=lr, weight_decay=wd, decoupled=decoupled)
            w_nwd, m_n, v_n = adam_step(w_nwd, g_n, m_n, v_n, step, lr=lr, weight_decay=0.0, decoupled=decoupled)
        # Also verify exact single-step zero-gradient shrinkage ratio
        w0 = np.array([2.0, 2.0])
        w1, _, _ = adam_step(w0, np.array([10.0, 0.01]), np.zeros(2), np.zeros(2), 1, lr=lr, weight_decay=wd, decoupled=decoupled)
        w1_nwd, _, _ = adam_step(w0, np.array([10.0, 0.01]), np.zeros(2), np.zeros(2), 1, lr=lr, weight_decay=0.0, decoupled=decoupled)
        decay_shift = w1_nwd - w1  # how much weight decay actually shrank each coordinate
        return {
            "final_w0": float(w[0]),
            "final_w1": float(w[1]),
            "step1_decay_shift_high_grad_coord": float(decay_shift[0]),
            "step1_decay_shift_low_grad_coord": float(decay_shift[1]),
            "step1_decay_ratio_low_over_high": float(decay_shift[1] / max(abs(decay_shift[0]), 1e-12)),
        }

    res_l2 = run(decoupled=False)
    res_w = run(decoupled=True)
    # In decoupled AdamW, step-1 weight decay shift is IDENTICAL (lr * wd * w0 = 0.02) on both coordinates
    assert abs(res_w["step1_decay_shift_high_grad_coord"] - lr * wd * 2.0) < 1e-12
    assert abs(res_w["step1_decay_shift_low_grad_coord"] - lr * wd * 2.0) < 1e-12
    # In coupled L2-Adam, the high-gradient coordinate gets essentially zero extra shrinkage while low-grad gets huge shrinkage
    assert res_l2["step1_decay_ratio_low_over_high"] > 100.0
    return {"coupled_l2_adam": res_l2, "decoupled_adamw": res_w}


# ---------------------------------------------------------------------------
# 4. Deterministic-hash MLP + Gradient Noise Scale (McCandlish et al., 2018)
# ---------------------------------------------------------------------------
def measure_gns_and_deterministic_mlp() -> dict[str, object]:
    tr, dev, te = load("train"), load("dev"), load("test")
    Xtr = deterministic_hashed_features(tr, dim=512, strip_stop_safe=True)
    Xdv = deterministic_hashed_features(dev, dim=512, strip_stop_safe=True)
    Xte = deterministic_hashed_features(te, dim=512, strip_stop_safe=True)
    ytr = np.array([LABELS.index(r["label"]) for r in tr], dtype=np.int64)
    ydv = np.array([LABELS.index(r["label"]) for r in dev], dtype=np.int64)
    yte = np.array([LABELS.index(r["label"]) for r in te], dtype=np.int64)
    em = LABELS.index("emergency")

    # Standardise feature scale gently (sublinear log1p counts)
    Xtr = np.log1p(Xtr); Xdv = np.log1p(Xdv); Xte = np.log1p(Xte)

    def estimate_b_noise(W1, b1, W2, b2, X, y, small_b=16, big_b=128, trials=24, seed=0):
        """Unbiased McCandlish et al. (2018) two-batch-size GNS estimator:
        G_sq = (B_big * ||g_big||^2 - B_small * ||g_small||^2) / (B_big - B_small)
        S    = (||g_small||^2 - ||g_big||^2) / (1/B_small - 1/B_big)
        B_noise = S / G_sq
        """
        r = np.random.default_rng(seed)
        sq_s, sq_b = [], []
        for _ in range(trials):
            idx_b = r.choice(len(X), size=big_b, replace=False)
            idx_s = idx_b[:small_b]
            _, gs = mlp_loss_and_grads(W1, b1, W2, b2, X[idx_s], y[idx_s])
            _, gb = mlp_loss_and_grads(W1, b1, W2, b2, X[idx_b], y[idx_b])
            ns = sum(float(np.sum(v * v)) for v in gs.values())
            nb = sum(float(np.sum(v * v)) for v in gb.values())
            sq_s.append(ns); sq_b.append(nb)
        mean_s = float(np.mean(sq_s))
        mean_b = float(np.mean(sq_b))
        g_sq = (big_b * mean_b - small_b * mean_s) / (big_b - small_b)
        trace_sigma = (mean_s - mean_b) / (1.0 / small_b - 1.0 / big_b)
        b_noise = trace_sigma / max(g_sq, 1e-12)
        return {"trace_sigma": trace_sigma, "true_grad_norm_sq": g_sq, "b_noise": b_noise}

    rng = np.random.default_rng(0)
    D_in, H, C = 512, 32, 3
    W1 = rng.normal(0.0, 1.0 / math.sqrt(D_in), (D_in, H))
    b1 = np.zeros(H)
    W2 = rng.normal(0.0, 1.0 / math.sqrt(H), (H, C))
    b2 = np.zeros(C)
    m_st = {k: np.zeros_like(v) for k, v in [("W1", W1), ("b1", b1), ("W2", W2), ("b2", b2)]}
    v_st = {k: np.zeros_like(v) for k, v in [("W1", W1), ("b1", b1), ("W2", W2), ("b2", b2)]}

    gns_init = estimate_b_noise(W1, b1, W2, b2, Xtr, ytr, seed=1)

    step = 0
    best_dev_f1 = -1.0
    best_weights = None
    best_epoch = 0
    dev_history = []
    for epoch in range(1, 13):
        perm = rng.permutation(len(Xtr))
        for start in range(0, len(Xtr), 64):
            idx = perm[start : start + 64]
            step += 1
            _, grads = mlp_loss_and_grads(W1, b1, W2, b2, Xtr[idx], ytr[idx])
            W1, m_st["W1"], v_st["W1"] = adam_step(W1, grads["W1"], m_st["W1"], v_st["W1"], step, lr=5e-3, weight_decay=0.01)
            b1, m_st["b1"], v_st["b1"] = adam_step(b1, grads["b1"], m_st["b1"], v_st["b1"], step, lr=5e-3, weight_decay=0.0)
            W2, m_st["W2"], v_st["W2"] = adam_step(W2, grads["W2"], m_st["W2"], v_st["W2"], step, lr=5e-3, weight_decay=0.01)
            b2, m_st["b2"], v_st["b2"] = adam_step(b2, grads["b2"], m_st["b2"], v_st["b2"], step, lr=5e-3, weight_decay=0.0)
        # Monitor strictly on DEV (never touch test during epoch selection!)
        dev_logits = np.tanh(Xdv @ W1 + b1) @ W2 + b2
        dev_pred = dev_logits.argmax(axis=1)
        dev_f1 = float(f1_score(ydv, dev_pred, average="macro"))
        dev_history.append({"epoch": epoch, "dev_macro_f1": round(dev_f1, 4)})
        if dev_f1 > best_dev_f1:
            best_dev_f1 = dev_f1
            best_epoch = epoch
            best_weights = (W1.copy(), b1.copy(), W2.copy(), b2.copy())

    gns_late = estimate_b_noise(W1, b1, W2, b2, Xtr, ytr, seed=2)
    bW1, bb1, bW2, bb2 = best_weights
    te_pred = (np.tanh(Xte @ bW1 + bb1) @ bW2 + bb2).argmax(axis=1)
    te_f1 = float(f1_score(yte, te_pred, average="macro"))
    te_em_rec = float(recall_score(yte == em, te_pred == em))

    # GNS increases as training converges and true gradient norm shrinks
    assert gns_late["b_noise"] > gns_init["b_noise"]
    assert stable_hash_bucket("pale_gums", 2048) == stable_hash_bucket("pale_gums", 2048)
    return {
        "deterministic_bucket_pale_gums_2048": stable_hash_bucket("pale_gums", 2048),
        "gns_epoch_0": gns_init,
        "gns_epoch_12": gns_late,
        "best_dev_epoch": best_epoch,
        "best_dev_macro_f1": best_dev_f1,
        "locked_test_macro_f1": te_f1,
        "locked_test_emergency_recall": te_em_rec,
    }


# ---------------------------------------------------------------------------
# 5. Mixed-precision swamping (BF16/FP16 vs FP32 master weights) & loss scaling
# ---------------------------------------------------------------------------
def verify_mixed_precision_swamping() -> dict[str, float]:
    # 1,000 tiny updates of delta = +1e-4 to w = 1.0 (exact result = 1.100000)
    steps, delta = 1000, 1e-4
    w_fp32 = np.float32(1.0)
    w_fp16 = np.float16(1.0)
    w_bf16 = round_to_bf16(np.array([1.0], dtype=np.float32))[0]

    for _ in range(steps):
        w_fp32 = np.float32(w_fp32 + np.float32(delta))
        w_fp16 = np.float16(w_fp16 + np.float16(delta))
        w_bf16 = round_to_bf16(np.array([w_bf16 + np.float32(delta)], dtype=np.float32))[0]

    # FP16 gradient underflow below smallest positive subnormal (~5.96e-8) rescued by S = 1024
    tiny_grad = 1e-8
    fp16_unscaled = float(np.float16(tiny_grad))
    S = 1024.0
    fp16_scaled_then_unscaled = float(np.float32(np.float16(tiny_grad * S)) / np.float32(S))

    assert abs(float(w_fp32) - 1.1) < 1e-4
    assert float(w_fp16) == 1.0  # completely swamped!
    assert float(w_bf16) == 1.0  # completely swamped!
    assert fp16_unscaled == 0.0  # underflowed to zero!
    assert abs(fp16_scaled_then_unscaled - tiny_grad) / tiny_grad < 0.05

    return {
        "exact_target": 1.1,
        "fp32_master_after_1000_steps": float(w_fp32),
        "pure_fp16_after_1000_steps": float(w_fp16),
        "pure_bf16_after_1000_steps": float(w_bf16),
        "fp16_unscaled_1e8_grad": fp16_unscaled,
        "fp16_loss_scaled_1024_recovered_grad": fp16_scaled_then_unscaled,
    }


def main() -> None:
    summary = {
        "evidence_label": "Actually executed experiment (Track 1 CPU, pure NumPy/SciPy + Juniper synthetic splits)",
        "init_variance_20_layers": verify_init_variance(),
        "mlp_backprop_verification": verify_mlp_backprop(),
        "adamw_vs_l2_adam": verify_adamw_vs_l2_adam(),
        "deterministic_mlp_and_gns": measure_gns_and_deterministic_mlp(),
        "mixed_precision_swamping": verify_mixed_precision_swamping(),
    }
    out_path = Path(__file__).resolve().parent / "mastery_optimisation_results.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
