from __future__ import annotations

import json

import numpy as np

from brain_rewire.data.adapters import (
    MOUBaseline,
    evaluate_mou_adapter_heldout,
    fit_mou_generator_and_input_cov,
)
from brain_rewire.experiments.gate_b import (
    FREEZE_MANIFEST_V8_PATH,
    assert_v8_clean_freeze_valid,
)
from brain_rewire.lyapunov.mou_cayley_smith import mou_sample_at_tr
from brain_rewire.stc.inversion import (
    V8CohortObservation,
    V8InversionConfig,
    V8NestedInverter,
)
from brain_rewire.stc.operator import (
    V8OperatorConfig,
    V8Parameters,
    V8SegmentSpec,
    V8TwoStageSTCOperator,
    compute_linear_response_u_ext,
    v6_openloop_bcm_send_rollout,
    v7_closed_loop_m4_rollout,
)


def _simulate_ou_timeseries(J: np.ndarray, S: np.ndarray, tr: float, n_t: int, seed: int) -> np.ndarray:
    rd = mou_sample_at_tr(J, S, tr_sec=tr)
    L_q = np.linalg.cholesky(0.5 * (rd.Q_tr + rd.Q_tr.T) + 1.0e-10 * np.eye(J.shape[0]))
    L_0 = np.linalg.cholesky(0.5 * (rd.Sigma0 + rd.Sigma0.T) + 1.0e-10 * np.eye(J.shape[0]))
    rng = np.random.default_rng(seed)
    X = np.empty((n_t, J.shape[0]), dtype=np.float64)
    X[0] = L_0 @ rng.standard_normal(J.shape[0])
    for t in range(1, n_t):
        X[t] = rd.M_tr @ X[t - 1] + L_q @ rng.standard_normal(J.shape[0])
    return X


def test_mou_adapter_fit_and_heldout_eval() -> None:
    rng = np.random.default_rng(101)
    n = 16
    W = rng.normal(0.0, 0.06, size=(n, n))
    np.fill_diagonal(W, 0.0)
    J_true = -0.6 * np.eye(n) + W
    A = rng.normal(0.0, 0.25, size=(n, n))
    S_true = A @ A.T + 0.4 * np.eye(n)
    C0 = np.abs(W) + 0.1 * np.ones((n, n))
    np.fill_diagonal(C0, 0.0)

    tr1 = _simulate_ou_timeseries(J_true, S_true, tr=1.5, n_t=400, seed=1)
    tr2 = _simulate_ou_timeseries(J_true, S_true, tr=1.5, n_t=400, seed=2)
    te1 = _simulate_ou_timeseries(J_true, S_true, tr=1.5, n_t=400, seed=3)

    Z_fit = np.vstack([tr1, tr2])
    X_fit = np.vstack([tr1[:-1], tr2[:-1]])
    Y_fit = np.vstack([tr1[1:], tr2[1:]])
    base, _, clip_frac = fit_mou_generator_and_input_cov(Z_fit, X_fit, Y_fit, tr_sec=1.5, C0=C0)
    rep = evaluate_mou_adapter_heldout(
        subject="syn-01",
        cohort="synthetic",
        baseline=base,
        Z_test=te1,
        X_test=te1[:-1],
        Y_test=te1[1:],
        n_fit_frames=len(Z_fit),
        primary_edge=(0, 8),
        psd_clip_frac=clip_frac,
    )
    assert rep.heldout_whole_brain_fc0_r > 0.90
    assert rep.psd_clip_energy_frac == 0.0
    assert base.J0.shape == (n, n)


def test_v8_synthetic_nested_recovery_and_baseline_rollouts() -> None:
    rng = np.random.default_rng(55)
    n = 14
    W = rng.normal(0.0, 0.06, size=(n, n))
    np.fill_diagonal(W, 0.0)
    J0 = -0.55 * np.eye(n) + W
    A = rng.normal(0.0, 0.2, size=(n, n))
    S0 = 0.5 * (A @ A.T + (A @ A.T).T) + 0.5 * np.eye(n)
    base = MOUBaseline.from_generator(J0, S0, tr_sec=1.5)

    b_stim = np.zeros(n, dtype=np.float64)
    b_stim[:3] = +1.0
    u, dx_norm = compute_linear_response_u_ext(base, b_stim, kappa_stim=0.55)
    assert u.shape == (n,) and np.all(u > 0.0) and np.isclose(np.max(np.abs(dx_norm)), 1.0, atol=1.0e-10)

    ones = np.ones(n, dtype=np.float64)
    segs = [
        V8SegmentSpec(duration_days=2.0, u_ext_active=u, mode="continuous"),
        V8SegmentSpec(duration_days=1.0, u_ext_active=ones, mode="continuous"),
    ]
    obs_u = [ones, u, ones]
    cfg = V8OperatorConfig()
    op = V8TwoStageSTCOperator(cfg, max_doubling_iters=24, tol=1.0e-11)
    p_true = V8Parameters(eta=1.2, alpha=1.8, beta=0.0, gamma=0.6, rho=0.5)
    tr = op.rollout(base, segs, p_true, obs_u_ext=obs_u, compute_lag_readouts=True)

    coh = V8CohortObservation(
        cohort_id="syn_m3",
        baseline=base,
        segments=segs,
        eval_indices=[1, 2],
        pre_indices=[0],
        fc0_obs=tr.FC0,
        alff_obs=tr.ALFF,
        fc_lag_asym_obs=tr.FC_lag_asym,
        obs_u_ext=obs_u,
        has_active_obs_drive=True,
        target_nodes=[0, 1, 2],
        tr_sec=1.5,
        n_effective_scans=20,
    )
    inv = V8NestedInverter(
        cfg,
        V8InversionConfig(max_nfev_per_start=15, n_bootstrap=0, n_workers=1),
        tol=1.0e-11,
    )
    res = inv.invert([coh], run_bootstrap=False)
    assert res.winner_ebic == "M3_STC_Core"
    est = res.models["M3_STC_Core"].params
    assert abs(est.eta - 1.2) < 0.08
    assert abs(est.alpha - 1.8) < 0.08
    assert abs(est.gamma - 0.6) < 0.08

    drv = np.zeros((3, n), dtype=np.float64)
    drv[1, :3] = 0.45
    fc6, alff6 = v6_openloop_bcm_send_rollout(base, drv, np.array([1.0, 7.0, 1.0]))
    fc7, alff7 = v7_closed_loop_m4_rollout(
        base,
        drv[1:],
        np.array([7.0, 1.0]),
        {"eta": 0.4, "beta": 0.2, "gamma": 0.3, "lam_pass": 0.1, "lam_act": 0.0, "tau_theta": 56.0},
    )
    assert fc6.shape == (3, n, n) and np.all(np.isfinite(fc6)) and np.all(np.isfinite(alff6))
    assert fc7.shape == (2, n, n) and np.all(np.isfinite(fc7)) and np.all(np.isfinite(alff7))


def test_v8_clean_freeze_lock_valid() -> None:
    if FREEZE_MANIFEST_V8_PATH.exists():
        man = assert_v8_clean_freeze_valid()
        assert man["version"] == "V8-clean"
        assert len(man["locked_file_sha256"]) == 8
