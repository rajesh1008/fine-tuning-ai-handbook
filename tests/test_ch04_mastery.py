"""Unit and numerical-equivalence tests for Chapter 4 Definitive Mastery lab and corrected implementations."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "corrected-implementations") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "corrected-implementations"))

from ch04.mastery_optimisation_lab import (
    measure_gns_and_deterministic_mlp,
    verify_adamw_vs_l2_adam,
    verify_init_variance,
    verify_mixed_precision_swamping,
    verify_mlp_backprop,
)
from ch04_corrected import round_to_bf16, stable_hash_bucket


def test_init_variance_xavier_collapses_relu_while_kaiming_preserves():
    res = verify_init_variance()
    assert res["relu_xavier_1_over_sqrt_n"]["layer_20_std"] < 0.01
    assert 0.3 < res["relu_kaiming_sqrt_2_over_n"]["layer_20_std"] < 1.5


def test_mlp_backprop_matches_central_finite_differences():
    res = verify_mlp_backprop()
    assert res["max_abs_grad_error"] < 1e-8


def test_decoupled_adamw_vs_coupled_l2_adam():
    res = verify_adamw_vs_l2_adam()
    assert abs(res["decoupled_adamw"]["step1_decay_ratio_low_over_high"] - 1.0) < 1e-12
    assert res["coupled_l2_adam"]["step1_decay_ratio_low_over_high"] > 100.0


def test_mixed_precision_swamping_and_loss_scaling():
    res = verify_mixed_precision_swamping()
    assert res["pure_bf16_after_1000_steps"] == 1.0
    assert res["pure_fp16_after_1000_steps"] == 1.0
    assert abs(res["fp32_master_after_1000_steps"] - 1.1) < 1e-4
    assert res["fp16_unscaled_1e8_grad"] == 0.0
    assert res["fp16_loss_scaled_1024_recovered_grad"] > 9e-9
    # Verify BF16 round-to-nearest-even behaviour on 1.0 + 1e-3
    assert float(round_to_bf16(np.array([1.0 + 1e-3], dtype=np.float32))[0]) == 1.0


def test_deterministic_hashing_and_gns_growth():
    res = measure_gns_and_deterministic_mlp()
    assert res["deterministic_bucket_pale_gums_2048"] == stable_hash_bucket("pale_gums", 2048)
    assert res["gns_epoch_12"]["b_noise"] > res["gns_epoch_0"]["b_noise"]
    assert res["locked_test_macro_f1"] > 0.70
