from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from brain_rewire_v9.baselines import (
    build_healthy_normative_reference,
    calibrate_rtm_gamma_on_controls,
    compute_normative_theta_m_init,
    predict_rtm_delta_fc0,
)
from brain_rewire_v9.eeg_adapter import generate_synthetic_eeg_baseline, load_eeg_file_mne
from brain_rewire_v9.guards import (
    ExternalFirewallError,
    SubjectLeakageError,
    assert_no_leaked_msc_subjects,
    assert_not_external_cohort,
    assert_phase2_authorized,
)
from brain_rewire_v9.inversion import compute_chen_chen_ebic
from brain_rewire_v9.operator import (
    V9Baseline,
    V9OperatorConfig,
    V9Parameters,
    V9SegmentSpec,
    V9TwoStageSTCOperator,
    build_structural_gate_matrix,
    drive_to_u_ext,
)


def _toy_baseline(n: int = 12, seed: int = 101) -> V9Baseline:
    rng = np.random.default_rng(seed)
    d0 = rng.uniform(0.6, 1.1, size=n)
    W0 = rng.normal(0.0, 0.08, size=(n, n))
    np.fill_diagonal(W0, 0.0)
    F = rng.normal(0.0, 0.3, size=(n, n))
    Q0 = F @ F.T + 0.5 * np.eye(n)
    C0 = np.abs(rng.normal(0.5, 0.3, size=(n, n)))
    C0 = 0.5 * (C0 + C0.T)
    np.fill_diagonal(C0, 0.0)
    return V9Baseline.from_generator(-np.diag(d0) + W0, Q0, tr_sec=2.0, C_tilde=build_structural_gate_matrix(C0, n))


def test_hard_external_firewall_blocks_phase2_cohorts() -> None:
    for ds in ("ds008174", "ds003823", "ds009133"):
        with pytest.raises(ExternalFirewallError):
            assert_not_external_cohort(f"data_v9_external/{ds}/sub-01.nii.gz")
        with pytest.raises(ExternalFirewallError):
            load_eeg_file_mne(f"data_v9_external/{ds}/sub-01.set", allow_phase2_authorized=False)


def test_phase2_authorization_rejects_missing_or_invalid_doi(tmp_path: Path) -> None:
    with pytest.raises(ExternalFirewallError):
        assert_phase2_authorized(tmp_path, None)
    with pytest.raises(ExternalFirewallError):
        assert_phase2_authorized(tmp_path, "not-a-doi")
    with pytest.raises(ExternalFirewallError):
        assert_phase2_authorized(tmp_path, "10.5281/zenodo.1234567")


def test_patch3_msc_subject_leakage_guard() -> None:
    assert_no_leaked_msc_subjects(["sub-MSC01", "sub-MSC03", "sub-MSC10"])
    with pytest.raises(SubjectLeakageError):
        assert_no_leaked_msc_subjects(["sub-MSC01", "sub-MSC02"])
    with pytest.raises(SubjectLeakageError):
        assert_no_leaked_msc_subjects(["sub-MSC06"])


def test_fixed_point_null_invariance_and_patch1_vjp() -> None:
    base = _toy_baseline(12, seed=42)
    op = V9TwoStageSTCOperator(V9OperatorConfig(coupling_mode="additive", capture_bound_cb=0.65), max_doubling_iters=28, tol=1.0e-14)
    ones = np.ones(12)
    a0, _ = op._active_activity(base, np.zeros((12, 12)), np.zeros((12, 12)), np.zeros(12), ones)
    assert float(np.max(np.abs(a0 - 1.0))) <= 1.0e-14

    drv = np.zeros(12); drv[:3] = -0.50
    u = drive_to_u_ext(drv)
    tr_null = op.rollout(base, [V9SegmentSpec(7.0, u, "continuous")], V9Parameters(eta=0, alpha=0, beta=0, gamma=0, rho=0.5))
    assert float(np.max(np.abs(tr_null.FC0[-1] - tr_null.FC0[0]))) == 0.0

    rng = np.random.default_rng(7)
    W_l = rng.normal(0, 1, (12, 12)); W_l = 0.5 * (W_l + W_l.T)
    w_a = rng.normal(0, 1, 12)
    segs = [V9SegmentSpec(2.0, u, "pulsed", pulse_days=0.1, cycle_days=1.0), V9SegmentSpec(0.05, u, "continuous")]
    p = V9Parameters(eta=1.1, alpha=2.2, beta=0.8, gamma=0.7, rho=0.4)
    _, grads = op.rollout_and_vjp_scalar_loss(base, segs, p, W_l, w_a)
    eps = 5.0e-5
    for k in ("eta", "alpha", "beta", "gamma", "rho"):
        v = getattr(p, k)
        lp, _ = op.rollout_and_vjp_scalar_loss(base, segs, p.model_copy(update={k: v + eps}), W_l, w_a)
        lm, _ = op.rollout_and_vjp_scalar_loss(base, segs, p.model_copy(update={k: v - eps}), W_l, w_a)
        fd = (lp - lm) / (2.0 * eps)
        rel = abs(grads[k] - fd) / max(abs(fd), 1.0e-12)
        assert rel <= 1.0e-7, f"VJP mismatch for {k}: rel={rel:.2e}"


def test_soft_bounded_capture_365d_and_zero_clinical_sham_drift() -> None:
    base = _toy_baseline(12, seed=99)
    cfg = V9OperatorConfig(coupling_mode="additive", capture_bound_cb=0.65, gate_bcm_by_drive=True)
    op = V9TwoStageSTCOperator(cfg, max_doubling_iters=24, tol=1.0e-11)
    drv = np.zeros(12); drv[:3] = +0.50
    u = drive_to_u_ext(drv)
    tr = op.rollout(base, [V9SegmentSpec(365.0, u, "continuous")], V9Parameters(eta=4.0, alpha=12.0, beta=0.0, gamma=0.0, rho=0.5), compute_lag_readouts=False)
    assert tr.max_abs_c < 0.65
    assert tr.worst_max_real_eig < 0.0
    assert tr.worst_min_sigma_eig > 0.0

    base_clin = V9Baseline.from_generator(base.J0, base.Sigma_in0, 2.0, C_tilde=base.C_tilde, theta_M_init=np.exp(0.3 * np.linspace(-2, 2, 12)))
    tr_sham = op.rollout(base_clin, [V9SegmentSpec(14.0, np.ones(12), "continuous")], V9Parameters(eta=1.5, alpha=3.0, beta=0.0, gamma=0.8, rho=0.5), compute_lag_readouts=False)
    assert float(np.max(np.abs(tr_sham.FC0[-1] - tr_sham.FC0[0]))) <= 1.0e-14


def test_chen_chen_ebic_and_lin2r_comparator() -> None:
    assert math.isclose(compute_chen_chen_ebic(100.0, 0, 6.0), 100.0)
    assert math.isclose(compute_chen_chen_ebic(100.0, 3, 6.0), 100.0 + 18.0 + math.log(10.0))
    assert math.isclose(compute_chen_chen_ebic(100.0, 5, 6.0), 100.0 + 30.0)

    base = _toy_baseline(12, seed=55)
    op = V9TwoStageSTCOperator(V9OperatorConfig(), max_doubling_iters=24, tol=1.0e-11)
    drv = np.zeros(12); drv[:3] = +0.50
    u = drive_to_u_ext(drv)
    p = V9Parameters(eta=1.5, alpha=3.0, beta=0.0, gamma=0.8, rho=0.5)
    tr_stc = op.rollout(base, [V9SegmentSpec(14.0, u, "continuous")], p, compute_lag_readouts=False)
    tr_lin = op.rollout_linear_two_rate(base, [V9SegmentSpec(14.0, u, "continuous")], p, compute_lag_readouts=False)
    assert np.all(np.isfinite(tr_lin.FC0))
    assert float(np.max(np.abs(tr_stc.FC0[-1] - tr_lin.FC0[-1]))) > 1.0e-3


def test_eeg_10ms_adapter_and_exact_zero_ulp_determinism() -> None:
    eb, _, rep = generate_synthetic_eeg_baseline(n_channels=12, dt_sec=0.010, n_samples=4000, seed=202690)
    assert rep["fc0_fit_r"] > 0.99
    assert rep["psd_clip_energy_frac"] < 1.0e-4
    assert rep["max_real_eig_J0"] < 0.0

    op = V9TwoStageSTCOperator(V9OperatorConfig(), max_doubling_iters=24, tol=1.0e-11)
    drv = np.zeros(12); drv[:3] = +0.50
    segs = [V9SegmentSpec(7.0, drive_to_u_ext(drv), "pulsed", pulse_days=0.5 / 24.0, cycle_days=1.0)]
    p = V9Parameters(eta=1.2, alpha=2.5, beta=0.2, gamma=0.7, rho=0.5)
    t1 = op.rollout(eb, segs, p)
    t2 = op.rollout(eb, segs, p)
    assert np.array_equal(t1.FC0, t2.FC0)
    assert np.array_equal(t1.ALFF, t2.ALFF)
    assert np.array_equal(t1.FC_lag_asym, t2.FC_lag_asym)


def test_rtm_calibration_and_normative_setpoint() -> None:
    rng = np.random.default_rng(123)
    fcs = []
    for _ in range(10):
        A = rng.normal(0, 0.2, (12, 12)); A = 0.5 * (A + A.T); np.fill_diagonal(A, 1.0)
        fcs.append(np.clip(A, -0.95, 0.95))
    norm = build_healthy_normative_reference(fcs)
    th0 = compute_normative_theta_m_init(fcs[0], norm, c_norm=0.0)
    assert np.allclose(th0, 1.0)
    th1 = compute_normative_theta_m_init(fcs[0], norm, c_norm=0.25)
    assert np.all(th1 > 0.0)
    recs = [(fcs[i], 0.5 * fcs[i] + 0.5 * norm.fc0_norm_mean, 0.70, norm.fc0_norm_mean) for i in range(10)]
    cal = calibrate_rtm_gamma_on_controls(recs)
    assert cal["control_rtm_mse_pct_gain"] > 50.0
    dfc = predict_rtm_delta_fc0(fcs[0], 0.70, norm.fc0_norm_mean, cal["gamma_rtm"])
    assert np.allclose(np.diag(dfc), 0.0)
