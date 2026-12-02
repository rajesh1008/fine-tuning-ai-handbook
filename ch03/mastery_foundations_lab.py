"""Chapter 3 Definitive Mastery Laboratory: Statistical Learning, Numerical Verification & Calibration.

Track 1 (CPU / Laptop). Executes deterministic, independently verified calculations on
Juniper's frozen synthetic triage splits (train=2,100, dev=450, test=450) and synthetic
unit fixtures without modifying any historical ``ch03/OUTPUT.txt`` results.

Experiments executed:
1. L2-regularised multinomial logistic regression (ERM / MAP): exact gradient and
   Hessian check against central finite differences (< 1e-7) and strict convexity check.
2. SGNS duplicate-target collision audit and exact gradient verification: compares
   historical fancy-indexing overwrite against corrected ``np.add.at``, plus Levy-Goldberg
   (2014) shifted-PMI correlation check on the Juniper corpus.
3. Bigram language-model normalisation & Gibbs' inequality: contrasts historical
   ``ch03/extras.py:bigram_lm`` mass leakage onto ``<s>`` with ``NormalisedBigramLM``
   and verifies OOV handling.
4. Proper scoring rules & post-hoc calibration (Guo et al., 2017; Gneiting & Raftery, 2007):
   compares Multinomial Naive Bayes, L2 Multinomial Logistic Regression, and dev-fitted
   temperature-scaled Naive Bayes on locked test NLL, multiclass Brier score, 10-bin ECE,
   macro-F1, and emergency recall.
5. Finite-sample concentration bounds (Hoeffding, 1963) vs. empirical bootstrap intervals.
6. Unicode / multilingual and clause-bounded negation audit (Welsh, Devanagari, Hinglish,
   and punctuated clinical notes).
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "corrected-implementations") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "corrected-implementations"))

from ch03_corrected import (  # noqa: E402
    NormalisedBigramLM,
    negation_scope_punctuated,
    sgns_pair_loss_and_grads,
    sgns_step_corrected,
    sgns_step_historical_buggy,
    tokenise_unicode,
)
from kiln.juniper import load, make_notes  # noqa: E402
from kiln.text import STOP_SAFE, negation_scope, tokenise  # noqa: E402

LABELS = ("routine", "urgent", "emergency")
LABEL_TO_IDX = {lbl: i for i, lbl in enumerate(LABELS)}


# ---------------------------------------------------------------------------
# 1. Exact L2-regularised multinomial logistic regression gradient & Hessian
# ---------------------------------------------------------------------------
def softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=1, keepdims=True)


def multinomial_logreg_loss_grad_hess(
    theta: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float, n_classes: int
) -> tuple[float, np.ndarray, np.ndarray]:
    """Average cross-entropy + (lam / 2) * ||W||_F^2 with exact gradient and Hessian.

    Parameters are packed as ``theta = W.reshape(-1)`` with shape ``(C * D,)``.
    """
    n, d = X.shape
    W = theta.reshape(n_classes, d)
    logits = X @ W.T
    probs = softmax_rows(logits)
    one_hot = np.eye(n_classes, dtype=np.float64)[y]

    # Numerically stable average negative log-likelihood + L2 penalty
    log_sum_exp = np.log(np.sum(np.exp(logits - logits.max(axis=1, keepdims=True)), axis=1)) + logits.max(axis=1)
    nll = float(np.mean(log_sum_exp - logits[np.arange(n), y]))
    loss = nll + 0.5 * lam * float(np.sum(W * W))

    grad = ((probs - one_hot).T @ X) / n + lam * W

    # Exact (C*D, C*D) block Hessian: H_{(c,k)} = (1/n) X^T diag(p_c (1_{c=k} - p_k)) X + lam * 1_{c=k} I
    H = np.zeros((n_classes * d, n_classes * d), dtype=np.float64)
    for c in range(n_classes):
        for k in range(n_classes):
            w_ck = probs[:, c] * ((1.0 if c == k else 0.0) - probs[:, k])
            block = (X.T * w_ck) @ X / n
            if c == k:
                block = block + lam * np.eye(d, dtype=np.float64)
            H[c * d : (c + 1) * d, k * d : (k + 1) * d] = block
    return loss, grad.reshape(-1), H


def verify_logreg_calculus() -> dict[str, float | bool]:
    rng = np.random.default_rng(7)
    n, d, c = 24, 5, 3
    X = rng.normal(0.0, 1.0, size=(n, d))
    y = rng.integers(0, c, size=n)
    theta = rng.normal(0.0, 0.3, size=c * d)
    lam = 0.25

    loss, grad, hess = multinomial_logreg_loss_grad_hess(theta, X, y, lam, c)
    eps = 1e-6
    num_grad = np.zeros_like(theta)
    num_hess = np.zeros_like(hess)
    for i in range(theta.size):
        step = np.zeros_like(theta)
        step[i] = eps
        lp, gp, _ = multinomial_logreg_loss_grad_hess(theta + step, X, y, lam, c)
        lm, gm, _ = multinomial_logreg_loss_grad_hess(theta - step, X, y, lam, c)
        num_grad[i] = (lp - lm) / (2.0 * eps)
        num_hess[:, i] = (gp - gm) / (2.0 * eps)

    grad_err = float(np.max(np.abs(grad - num_grad)))
    hess_err = float(np.max(np.abs(hess - num_hess)))
    min_eig = float(np.min(np.linalg.eigvalsh(hess)))
    assert grad_err < 1e-8, f"Gradient mismatch: {grad_err}"
    assert hess_err < 1e-7, f"Hessian mismatch: {hess_err}"
    assert min_eig >= lam - 1e-12, f"Expected strict convexity >= lam, got {min_eig}"
    return {
        "loss": loss,
        "max_abs_grad_error": grad_err,
        "max_abs_hess_error": hess_err,
        "min_hessian_eigenvalue": min_eig,
        "lambda": lam,
        "strictly_convex": bool(min_eig > 0.0),
    }


# ---------------------------------------------------------------------------
# 2. SGNS duplicate-target bug check + Levy-Goldberg shifted-PMI comparison
# ---------------------------------------------------------------------------
def verify_sgns_and_pmi() -> dict[str, float | int | bool]:
    # 2a. Finite-difference gradient check with explicit duplicate targets [1, 1, 2, 2]
    rng = np.random.default_rng(13)
    V_small, D_small = 6, 4
    W = rng.normal(0.0, 0.4, size=(V_small, D_small))
    C = rng.normal(0.0, 0.4, size=(V_small, D_small))
    targets = np.array([1, 1, 2, 2], dtype=np.int64)  # positive o=1 collided with a negative!
    labels = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    loss0, grad_w, grad_c_map = sgns_pair_loss_and_grads(W[0], C, targets, labels)
    eps = 1e-6
    num_grad_w = np.zeros(D_small)
    for j in range(D_small):
        w_p = W[0].copy(); w_p[j] += eps
        w_m = W[0].copy(); w_m[j] -= eps
        lp, _, _ = sgns_pair_loss_and_grads(w_p, C, targets, labels)
        lm, _, _ = sgns_pair_loss_and_grads(w_m, C, targets, labels)
        num_grad_w[j] = (lp - lm) / (2.0 * eps)

    grad_w_err = float(np.max(np.abs(grad_w - num_grad_w)))
    max_grad_c_err = 0.0
    for idx, analytic_g in grad_c_map.items():
        num_g = np.zeros(D_small)
        for j in range(D_small):
            C_p = C.copy(); C_p[idx, j] += eps
            C_m = C.copy(); C_m[idx, j] -= eps
            lp, _, _ = sgns_pair_loss_and_grads(W[0], C_p, targets, labels)
            lm, _, _ = sgns_pair_loss_and_grads(W[0], C_m, targets, labels)
            num_g[j] = (lp - lm) / (2.0 * eps)
        max_grad_c_err = max(max_grad_c_err, float(np.max(np.abs(analytic_g - num_g))))

    # Contrast single-step parameter update between corrected np.add.at and buggy fancy indexing
    W_corr, C_corr = W.copy(), C.copy()
    W_bug, C_bug = W.copy(), C.copy()
    lr = 0.1
    sgns_step_corrected(W_corr, C_corr, 0, targets, labels, lr)
    sgns_step_historical_buggy(W_bug, C_bug, 0, targets, labels, lr)
    bug_vs_exact_c1_diff = float(np.linalg.norm(C_corr[1] - C_bug[1]))

    assert grad_w_err < 1e-8
    assert max_grad_c_err < 1e-8
    assert bug_vs_exact_c1_diff > 1e-3

    # 2b. Measure collision rate on Juniper's 6,000-note SGNS corpus & fit corrected SGNS
    sents = [tokenise(r["text"]) for r in make_notes(6000, seed=11)]
    cnt = Counter(w for s in sents for w in s)
    vocab = [w for w, c in cnt.items() if c >= 5]
    ix = {w: i for i, w in enumerate(vocab)}
    V, D = len(vocab), 32
    noise = np.array([cnt[w] ** 0.75 for w in vocab], dtype=np.float64)
    noise /= noise.sum()

    # Co-occurrence counts within window=3 for empirical shifted PMI
    cooc = np.zeros((V, V), dtype=np.float64)
    for s in sents:
        ids = [ix[w] for w in s if w in ix]
        for i, c_id in enumerate(ids):
            for o_id in ids[max(0, i - 3) : i] + ids[i + 1 : i + 4]:
                cooc[c_id, o_id] += 1.0

    # Train corrected SGNS (1 pass over 6,000 notes for fast reproducible check, seed=0)
    rng_tr = np.random.default_rng(0)
    W_tr = rng_tr.normal(0.0, 0.1, (V, D))
    C_tr = np.zeros((V, D))
    k_neg = 5
    coll_any = coll_pos = total_pairs = 0
    for epoch in range(2):
        for s in sents:
            ids = [ix[w] for w in s if w in ix]
            for i, c_id in enumerate(ids):
                for o_id in ids[max(0, i - 3) : i] + ids[i + 1 : i + 4]:
                    negs = rng_tr.choice(V, k_neg, p=noise)
                    targets_pair = np.r_[o_id, negs]
                    labels_pair = np.r_[1.0, np.zeros(k_neg)]
                    if epoch == 0:
                        total_pairs += 1
                        if len(set(targets_pair.tolist())) < len(targets_pair):
                            coll_any += 1
                        if o_id in negs:
                            coll_pos += 1
                    sgns_step_corrected(W_tr, C_tr, c_id, targets_pair, labels_pair, lr=0.05)

    # Compare W_tr @ C_tr.T with Levy & Goldberg (2014) shifted PMI under unigram^0.75 noise
    # Exact stationary point for unigram^0.75 noise: log( #(w,c) * |D| / (#(w) * (#(c)^0.75 / Z) * |D|) ) - log k
    # i.e. log( P(w, c) / (P(w) * P_noise(c)) ) - log k
    total_cooc = cooc.sum()
    p_w = cooc.sum(axis=1) / total_cooc
    p_wc = cooc / total_cooc
    # Noise distribution over context words
    mask = cooc >= 20  # frequent pairs where SGD has enough updates to approach stationary point
    dot_mat = W_tr @ C_tr.T
    rows_i, cols_j = np.where(mask)
    shifted_pmi = np.log(p_wc[rows_i, cols_j] / (p_w[rows_i] * noise[cols_j])) - math.log(k_neg)
    learned_dots = dot_mat[rows_i, cols_j]
    corr = float(np.corrcoef(shifted_pmi, learned_dots)[0, 1])

    return {
        "duplicate_target_grad_w_err": grad_w_err,
        "duplicate_target_grad_c_err": max_grad_c_err,
        "buggy_vs_exact_c1_l2_diff": bug_vs_exact_c1_diff,
        "epoch1_pairs": total_pairs,
        "any_collision_rate": coll_any / total_pairs,
        "positive_overwritten_rate": coll_pos / total_pairs,
        "frequent_pairs_evaluated": int(rows_i.size),
        "sgns_vs_shifted_pmi_pearson_r": corr,
    }


# ---------------------------------------------------------------------------
# 3. Bigram LM normalisation & Gibbs' inequality check
# ---------------------------------------------------------------------------
def verify_bigram_normalisation_and_gibbs(tr_texts: list[str], te_texts: list[str]) -> dict[str, float | bool]:
    # Historical bigram_lm (from ch03/extras.py)
    uni, bi = Counter(), Counter()
    for t in tr_texts:
        w = ["<s>"] + tokenise(t) + ["</s>"]
        uni.update(w[:-1])
        bi.update(zip(w, w[1:]))
    V_hist = len(set(uni) | {"</s>"})
    reachable = sorted((set(uni) - {"<s>"}) | {"</s>"})
    hist_prob = lambda a, b: (bi[(a, b)] + 1.0) / (uni[a] + 1.0 * V_hist)
    hist_sum_dog_add1 = sum(hist_prob("dog", b) for b in reachable)

    # Corrected NormalisedBigramLM
    lm_corr = NormalisedBigramLM(k=0.01, tokeniser=tokenise).fit(tr_texts)
    max_norm_err = max(abs(lm_corr.distribution_sum(a) - 1.0) for a in (["<s>"] + sorted(lm_corr.vocab) + ["<unk>"]))
    assert max_norm_err < 1e-12, f"Distribution not normalised: {max_norm_err}"

    ppl_te = lm_corr.perplexity(te_texts)
    oov_note = "patient presented with xylitol toxicity and acute azotaemia"
    ppl_oov = lm_corr.perplexity([oov_note])
    assert math.isfinite(ppl_oov)

    # Gibbs' inequality numerical check: H(P, Q) - H(P) == D_KL(P || Q) >= 0
    P = np.array([0.5, 0.3, 0.15, 0.05], dtype=np.float64)
    Q = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    H_P = float(-np.sum(P * np.log(P)))
    H_PQ = float(-np.sum(P * np.log(Q)))
    D_KL = float(np.sum(P * np.log(P / Q)))
    gibbs_identity_err = abs((H_PQ - H_P) - D_KL)
    assert gibbs_identity_err < 1e-15 and D_KL > 0.0

    return {
        "historical_V_includes_bos": V_hist,
        "corrected_V_next_with_unk": len(lm_corr.next_vocab),
        "historical_sum_over_reachable_dog_add1": hist_sum_dog_add1,
        "corrected_max_prob_sum_error": max_norm_err,
        "corrected_test_perplexity_k001": ppl_te,
        "corrected_oov_note_perplexity": ppl_oov,
        "gibbs_identity_error": gibbs_identity_err,
        "gibbs_kl_nats": D_KL,
    }


# ---------------------------------------------------------------------------
# 4. Proper scoring rules & calibration (NB vs LogReg vs Temp-Scaled NB)
# ---------------------------------------------------------------------------
def multiclass_nll(y_idx: np.ndarray, probs: np.ndarray) -> float:
    p_true = np.clip(probs[np.arange(len(y_idx)), y_idx], 1e-15, 1.0)
    return float(-np.mean(np.log(p_true)))


def multiclass_brier(y_idx: np.ndarray, probs: np.ndarray) -> float:
    one_hot = np.eye(probs.shape[1], dtype=np.float64)[y_idx]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(y_idx: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_idx).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(y_idx)) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def evaluate_calibration(tr: list[dict], dev: list[dict], te: list[dict]) -> dict[str, dict[str, float]]:
    prep = lambda t: negation_scope([w for w in tokenise(t) if w not in STOP_SAFE])
    y_tr = np.array([LABEL_TO_IDX[r["label"]] for r in tr])
    y_dev = np.array([LABEL_TO_IDX[r["label"]] for r in dev])
    y_te = np.array([LABEL_TO_IDX[r["label"]] for r in te])

    bow = CountVectorizer(tokenizer=prep, token_pattern=None, ngram_range=(1, 2)).fit([r["text"] for r in tr])
    tfidf = TfidfVectorizer(tokenizer=prep, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True).fit(
        [r["text"] for r in tr]
    )

    Xtr_bow, Xdev_bow, Xte_bow = (
        bow.transform([r["text"] for r in tr]),
        bow.transform([r["text"] for r in dev]),
        bow.transform([r["text"] for r in te]),
    )
    Xtr_tf, Xdev_tf, Xte_tf = (
        tfidf.transform([r["text"] for r in tr]),
        tfidf.transform([r["text"] for r in dev]),
        tfidf.transform([r["text"] for r in te]),
    )

    nb = MultinomialNB(alpha=0.5).fit(Xtr_bow, y_tr)
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr_tf, y_tr)

    # Fit temperature T > 0 on DEV ONLY (never touch test) for both NB and LR
    dev_jll = nb._joint_log_likelihood(Xdev_bow)
    te_jll = nb._joint_log_likelihood(Xte_bow)
    res_nb = minimize_scalar(
        lambda log_t: multiclass_nll(y_dev, softmax_rows(dev_jll / math.exp(log_t))),
        bounds=(-2.0, 4.0),
        method="bounded",
    )
    T_nb = math.exp(float(res_nb.x))

    dev_lr_logits = lr.decision_function(Xdev_tf)
    te_lr_logits = lr.decision_function(Xte_tf)
    res_lr = minimize_scalar(
        lambda log_t: multiclass_nll(y_dev, softmax_rows(dev_lr_logits / math.exp(log_t))),
        bounds=(-3.0, 3.0),
        method="bounded",
    )
    T_lr = math.exp(float(res_lr.x))

    probs_nb = softmax_rows(te_jll)
    probs_nb_cal = softmax_rows(te_jll / T_nb)
    probs_lr = lr.predict_proba(Xte_tf)
    probs_lr_cal = softmax_rows(te_lr_logits / T_lr)

    def summarise(probs: np.ndarray, extra: dict[str, float] | None = None) -> dict[str, float]:
        pred = probs.argmax(axis=1)
        macro_f1 = float(f1_score(y_te, pred, average="macro"))
        em_mask = y_te == LABEL_TO_IDX["emergency"]
        em_recall = float(np.mean(pred[em_mask] == LABEL_TO_IDX["emergency"]))
        out = {
            "macro_f1": macro_f1,
            "emergency_recall": em_recall,
            "nll": multiclass_nll(y_te, probs),
            "brier": multiclass_brier(y_te, probs),
            "ece_10bin": expected_calibration_error(y_te, probs, n_bins=10),
            "mean_max_confidence": float(np.mean(probs.max(axis=1))),
            "accuracy": float(np.mean(pred == y_te)),
        }
        if extra:
            out.update(extra)
        return out

    nb_raw = summarise(probs_nb)
    nb_cal = summarise(probs_nb_cal, {"dev_fitted_temperature": T_nb})
    lr_raw = summarise(probs_lr)
    lr_cal = summarise(probs_lr_cal, {"dev_fitted_temperature": T_lr})

    # Temperature scaling preserves argmax exactly
    assert abs(nb_raw["macro_f1"] - nb_cal["macro_f1"]) < 1e-12
    assert abs(nb_raw["emergency_recall"] - nb_cal["emergency_recall"]) < 1e-12
    assert abs(lr_raw["macro_f1"] - lr_cal["macro_f1"]) < 1e-12
    # And improves NLL and Brier on held-out test for both models
    assert nb_cal["nll"] < nb_raw["nll"]
    assert nb_cal["brier"] < nb_raw["brier"]
    assert lr_cal["nll"] < lr_raw["nll"]
    assert lr_cal["brier"] < lr_raw["brier"]

    return {
        "naive_bayes_raw": nb_raw,
        "naive_bayes_temp_scaled": nb_cal,
        "logistic_regression_raw": lr_raw,
        "logistic_regression_temp_scaled": lr_cal,
    }


# ---------------------------------------------------------------------------
# 5. Hoeffding concentration bounds vs. bootstrap intervals
# ---------------------------------------------------------------------------
def compare_hoeffding_and_bootstrap(te: list[dict], probs_lr: np.ndarray) -> dict[str, dict[str, float]]:
    y_te = np.array([LABEL_TO_IDX[r["label"]] for r in te])
    pred = probs_lr.argmax(axis=1)
    rng = np.random.default_rng(0)

    def analyse(name: str, hits: np.ndarray) -> dict[str, float]:
        n = int(hits.size)
        p_hat = float(np.mean(hits))
        eps_hoeff = math.sqrt(math.log(2.0 / 0.05) / (2.0 * n))
        boot = [float(np.mean(rng.choice(hits, size=n, replace=True))) for _ in range(2000)]
        b_lo, b_hi = np.percentile(boot, [2.5, 97.5])
        return {
            "n": n,
            "point_estimate": p_hat,
            "hoeffding_half_width_95": eps_hoeff,
            "hoeffding_95_lo": max(0.0, p_hat - eps_hoeff),
            "hoeffding_95_hi": min(1.0, p_hat + eps_hoeff),
            "bootstrap_95_lo": float(b_lo),
            "bootstrap_95_hi": float(b_hi),
        }

    em_mask = y_te == LABEL_TO_IDX["emergency"]
    rab_mask = np.array([r["species"] == "rabbit" for r in te])
    return {
        "overall_accuracy_n450": analyse("all", (pred == y_te).astype(np.float64)),
        "emergency_recall_n136": analyse("emergency", (pred[em_mask] == LABEL_TO_IDX["emergency"]).astype(np.float64)),
        "rabbit_accuracy_n35": analyse("rabbit", (pred[rab_mask] == y_te[rab_mask]).astype(np.float64)),
    }


# ---------------------------------------------------------------------------
# 6. Unicode / multilingual & clause-boundary negation audit
# ---------------------------------------------------------------------------
def audit_unicode_and_negation() -> dict[str, object]:
    samples = {
        "clinical_semicolon": "13yo dog, no vomiting; pale gums, collapsed",
        "welsh_diacritics": "Ci yn yfed dŵr â phoen yn ei stumog, dim bwyta",
        "hindi_devanagari": "कुत्ता सुबह से उल्टी कर रहा है और खाना नहीं खा रहा",
        "hinglish_codeswitch": "13yo dog ko subah se vomiting hai, khana nahi kha raha",
    }
    report = {}
    for key, text in samples.items():
        ascii_toks = tokenise(text)
        uni_toks = tokenise_unicode(text, keep_punctuation=False)
        report[key] = {
            "historical_ascii_tokens": ascii_toks,
            "corrected_unicode_tokens": uni_toks,
            "ascii_token_count": len(ascii_toks),
            "unicode_token_count": len(uni_toks),
        }

    clin = samples["clinical_semicolon"]
    hist_neg = negation_scope([w for w in tokenise(clin) if w not in STOP_SAFE])
    corr_neg = negation_scope_punctuated(
        [w for w in tokenise_unicode(clin, keep_punctuation=True) if w not in STOP_SAFE]
    )
    assert "NEG_pale" in hist_neg and "NEG_gums" in hist_neg
    assert "pale" in corr_neg and "gums" in corr_neg and "NEG_vomiting" in corr_neg
    assert report["hindi_devanagari"]["ascii_token_count"] == 0
    assert report["hindi_devanagari"]["unicode_token_count"] > 0

    return {
        "tokenisation_comparison": report,
        "clinical_negation_historical": hist_neg,
        "clinical_negation_corrected": corr_neg,
    }


def main() -> None:
    tr, dev, te = load("train"), load("dev"), load("test")
    tr_texts = [r["text"] for r in tr]
    te_texts = [r["text"] for r in te]

    logreg_check = verify_logreg_calculus()
    sgns_check = verify_sgns_and_pmi()
    bigram_check = verify_bigram_normalisation_and_gibbs(tr_texts, te_texts)
    cal_results = evaluate_calibration(tr, dev, te)

    # Recompute LR probs cleanly for Hoeffding comparison
    prep = lambda t: negation_scope([w for w in tokenise(t) if w not in STOP_SAFE])
    tfidf = TfidfVectorizer(tokenizer=prep, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True).fit(tr_texts)
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(
        tfidf.transform(tr_texts), np.array([LABEL_TO_IDX[r["label"]] for r in tr])
    )
    hoeffding_results = compare_hoeffding_and_bootstrap(te, lr.predict_proba(tfidf.transform(te_texts)))
    unicode_audit = audit_unicode_and_negation()

    summary = {
        "evidence_label": "Actually executed experiment (Track 1 CPU, Juniper synthetic fixture + exact numerical checks)",
        "splits": {"train": len(tr), "dev": len(dev), "test": len(te)},
        "logreg_numerical_verification": logreg_check,
        "sgns_audit_and_shifted_pmi": sgns_check,
        "bigram_normalisation_and_gibbs": bigram_check,
        "calibration_and_proper_scoring": cal_results,
        "hoeffding_vs_bootstrap": hoeffding_results,
        "unicode_and_negation_audit": unicode_audit,
    }
    out_path = Path(__file__).resolve().parent / "mastery_foundations_results.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
