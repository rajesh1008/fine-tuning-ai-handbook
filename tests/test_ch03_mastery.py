"""Unit and numerical-equivalence tests for Chapter 3 Definitive Mastery lab and corrected implementations."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "corrected-implementations") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "corrected-implementations"))

from ch03.mastery_foundations_lab import (
    audit_unicode_and_negation,
    evaluate_calibration,
    verify_bigram_normalisation_and_gibbs,
    verify_logreg_calculus,
    verify_sgns_and_pmi,
)
from ch03_corrected import (
    NormalisedBigramLM,
    negation_scope_punctuated,
    sgns_pair_loss_and_grads,
    sgns_step_corrected,
    sgns_step_historical_buggy,
    tokenise_unicode,
)
from kiln.juniper import load


def test_logreg_gradient_and_hessian_match_finite_differences():
    res = verify_logreg_calculus()
    assert res["max_abs_grad_error"] < 1e-8
    assert res["max_abs_hess_error"] < 1e-7
    assert res["strictly_convex"] is True


def test_sgns_duplicate_targets_accumulate_correctly():
    rng = np.random.default_rng(99)
    W = rng.normal(0.0, 0.3, (5, 4))
    C = rng.normal(0.0, 0.3, (5, 4))
    targets = np.array([2, 2], dtype=np.int64)
    labels = np.array([1.0, 0.0], dtype=np.float64)

    _, _, grad_map = sgns_pair_loss_and_grads(W[0], C, targets, labels)
    W_c, C_c = W.copy(), C.copy()
    W_b, C_b = W.copy(), C.copy()
    sgns_step_corrected(W_c, C_c, 0, targets, labels, lr=0.1)
    sgns_step_historical_buggy(W_b, C_b, 0, targets, labels, lr=0.1)

    np.testing.assert_allclose(C_c[2], C[2] - 0.1 * grad_map[2], atol=1e-12)
    assert np.linalg.norm(C_c[2] - C_b[2]) > 1e-2


def test_bigram_lm_normalisation_and_oov():
    lm = NormalisedBigramLM(k=0.1).fit(["dog collapsed in garden", "cat eating well"])
    for ctx in ["<s>", "dog", "cat", "<unk>", "unseen_word"]:
        assert abs(lm.distribution_sum(ctx) - 1.0) < 1e-12
    assert lm.prob("dog", "<s>") == 0.0
    ppl = lm.perplexity(["completely novel clinical phrasing"])
    assert math.isfinite(ppl) and ppl > 1.0


def test_calibration_improves_naive_bayes_without_changing_macro_f1():
    tr, dev, te = load("train"), load("dev"), load("test")
    res = evaluate_calibration(tr, dev, te)
    raw = res["naive_bayes_raw"]
    cal = res["naive_bayes_temp_scaled"]
    lr_raw = res["logistic_regression_raw"]
    lr_cal = res["logistic_regression_temp_scaled"]
    assert abs(raw["macro_f1"] - cal["macro_f1"]) < 1e-12
    assert cal["dev_fitted_temperature"] > 1.0
    assert cal["nll"] < raw["nll"]
    assert cal["brier"] < raw["brier"]
    assert cal["ece_10bin"] < raw["ece_10bin"]
    assert abs(lr_raw["macro_f1"] - lr_cal["macro_f1"]) < 1e-12
    assert lr_cal["dev_fitted_temperature"] < 1.0
    assert lr_cal["nll"] < lr_raw["nll"]
    assert lr_cal["brier"] < lr_raw["brier"]
    assert lr_cal["ece_10bin"] < lr_raw["ece_10bin"]


def test_unicode_tokenisation_and_punctuated_negation():
    audit = audit_unicode_and_negation()
    hindi = audit["tokenisation_comparison"]["hindi_devanagari"]
    assert hindi["ascii_token_count"] == 0
    assert hindi["corrected_unicode_tokens"] == [
        "कुत्ता",
        "सुबह",
        "से",
        "उल्टी",
        "कर",
        "रहा",
        "है",
        "और",
        "खाना",
        "नहीं",
        "खा",
        "रहा",
    ]
    welsh = audit["tokenisation_comparison"]["welsh_diacritics"]
    assert "dŵr" in welsh["corrected_unicode_tokens"]
    assert "dŵr" not in welsh["historical_ascii_tokens"]
    assert "NEG_vomiting" in audit["clinical_negation_corrected"]
    assert "pale" in audit["clinical_negation_corrected"]
    assert "NEG_pale" not in audit["clinical_negation_corrected"]
    assert tokenise_unicode("dŵr gân")[0] == "dŵr"
    assert negation_scope_punctuated(["no", "vomiting", ";", "pale", "gums"]) == [
        "no",
        "NEG_vomiting",
        "pale",
        "gums",
    ]


def test_full_sgns_and_bigram_verifications():
    tr = [r["text"] for r in load("train")]
    te = [r["text"] for r in load("test")]
    bg = verify_bigram_normalisation_and_gibbs(tr, te)
    assert bg["corrected_max_prob_sum_error"] < 1e-12
    assert bg["historical_sum_over_reachable_dog_add1"] < 1.0
    sg = verify_sgns_and_pmi()
    assert sg["positive_overwritten_rate"] > 0.04
    assert sg["sgns_vs_shifted_pmi_pearson_r"] > 0.60
