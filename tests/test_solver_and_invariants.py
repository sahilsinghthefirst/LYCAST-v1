from __future__ import annotations

import gc

import numpy as np
import pytest

from brain_rewire.data.adapters import MOUBaseline
from brain_rewire.data.atlas import (
    MSC_EXCLUDED_OVERLAP_SUBJECTS,
    SubjectLeakageError,
    assert_no_leaked_subject,
    assert_v4_full_rank_rules,
    get_msc_false_alarm_subjects,
    validate_msc_false_alarm_cohort,
)
from brain_rewire.lyapunov.mou_cayley_smith import (
    continuous_lyapunov_residual,
    continuous_lyapunov_vjp_numpy,
    max_real_eigenvalue,
    mou_sample_at_tr,
    solve_continuous_lyapunov_cayley_smith_numpy,
    solve_continuous_lyapunov_scipy_reference,
)
from brain_rewire.stc.operator import (
    V8OperatorConfig,
    V8Parameters,
    V8SegmentSpec,
    V8TwoStageSTCOperator,
    drive_to_u_ext,
)


def _make_hurwitz_system(n: int = 12, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, 0.08, size=(n, n))
    np.fill_diagonal(W, 0.0)
    J = -0.65 * np.eye(n) + W
    A = rng.normal(0.0, 0.2, size=(n, n))
    S = A @ A.T + 0.5 * np.eye(n)
    return J, 0.5 * (S + S.T)


def test_cayley_smith_matches_scipy_and_vjp_matches_fd() -> None:
    J, S = _make_hurwitz_system(n=12, seed=7)
    assert max_real_eigenvalue(J) < 0.0
    P_cs = solve_continuous_lyapunov_cayley_smith_numpy(J, S)
    P_sp = solve_continuous_lyapunov_scipy_reference(J, S)
    assert np.max(np.abs(P_cs - P_sp)) < 1.0e-12
    assert continuous_lyapunov_residual(J, S, P_cs) < 1.0e-12

    rng = np.random.default_rng(11)
    G_raw = rng.normal(size=(12, 12))
    G = 0.5 * (G_raw + G_raw.T)
    dJ, dS = continuous_lyapunov_vjp_numpy(J, S, P_cs, G)

    eps = 1.0e-6
    for i, j in [(0, 1), (3, 3), (5, 9), (11, 2)]:
        Jp, Jm = J.copy(), J.copy()
        Jp[i, j] += eps
        Jm[i, j] -= eps
        fd_j = float(
            np.sum(
                G
                * (
                    solve_continuous_lyapunov_cayley_smith_numpy(Jp, S)
                    - solve_continuous_lyapunov_cayley_smith_numpy(Jm, S)
                )
            )
            / (2.0 * eps)
        )
        assert abs(dJ[i, j] - fd_j) < 1.0e-8

        Sp, Sm = S.copy(), S.copy()
        Sp[i, j] += eps
        Sm[i, j] -= eps
        fd_s = float(
            np.sum(
                G
                * (
                    solve_continuous_lyapunov_cayley_smith_numpy(J, Sp)
                    - solve_continuous_lyapunov_cayley_smith_numpy(J, Sm)
                )
            )
            / (2.0 * eps)
        )
        assert abs(dS[i, j] - fd_s) < 1.0e-8


def test_mou_sample_at_tr_spd_and_tr_invariance() -> None:
    J, S = _make_hurwitz_system(n=10, seed=19)
    r1 = mou_sample_at_tr(J, S, tr_sec=1.1)
    r2 = mou_sample_at_tr(J, S, tr_sec=2.2)
    assert np.min(np.linalg.eigvalsh(r1.Q_tr)) > 0.0
    assert np.min(np.linalg.eigvalsh(r2.Q_tr)) > 0.0
    assert np.max(np.abs(r1.Sigma0 - r2.Sigma0)) < 1.0e-12
    assert np.max(np.abs(r1.FC0 - r2.FC0)) < 1.0e-12


def test_v8_operator_fixed_point_null_and_patch1_adjoint_vjp() -> None:
    from brain_rewire.experiments.gate_a import make_synthetic_baseline

    base = make_synthetic_baseline(n_rois=16, seed=202684, tr_sec=1.25)
    op = V8TwoStageSTCOperator(V8OperatorConfig(), max_doubling_iters=24, tol=1.0e-14)
    ones = np.ones(16, dtype=np.float64)
    u_pos = drive_to_u_ext(np.where(np.arange(16) < 5, +0.45, 0.0))

    tr_fp = op.rollout(
        base,
        [V8SegmentSpec(duration_days=1.0, u_ext_active=ones, mode="continuous")],
        V8Parameters(eta=0.8, alpha=1.2, beta=0.4, gamma=0.5, rho=0.35),
        obs_u_ext=[ones, ones],
        compute_lag_readouts=False,
    )
    assert float(np.max(np.abs(tr_fp.FC0[-1] - tr_fp.FC0[0]))) < 1.0e-13

    tr_null = op.rollout(
        base,
        [V8SegmentSpec(duration_days=7.0, u_ext_active=u_pos, mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0)],
        V8Parameters(eta=0.0, alpha=0.0, beta=0.0, gamma=0.0, rho=0.5),
        obs_u_ext=[ones, ones],
        compute_lag_readouts=False,
    )
    assert float(np.max(np.abs(tr_null.FC0[-1] - tr_null.FC0[0]))) == 0.0

    u_neg = drive_to_u_ext(np.where((np.arange(16) >= 5) & (np.arange(16) < 10), -0.50, 0.0))
    segs = [
        V8SegmentSpec(duration_days=12.0, u_ext_active=u_pos, mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0),
        V8SegmentSpec(duration_days=3.0, u_ext_active=u_neg, mode="continuous"),
        V8SegmentSpec(duration_days=2.0, u_ext_active=ones, mode="continuous"),
    ]
    obs_u = [ones, ones, u_neg, ones]
    rng = np.random.default_rng(202683)
    G_raw = rng.normal(size=(4, 16, 16))
    G_sig = 0.5 * (G_raw + np.swapaxes(G_raw, -1, -2))
    G_sig[0] = 0.0

    params = V8Parameters(eta=0.95, alpha=2.5, beta=0.75, gamma=0.85, rho=0.35, lam_act=0.40)
    vjp = op.rollout_vjp(base, segs, params, G_sig, obs_u_ext=obs_u, exact_cycles=False)
    eps = 1.0e-5
    for k in ("eta", "alpha", "beta", "gamma", "rho", "lam_act"):
        val = float(getattr(params, k))
        tp = op.rollout(base, segs, params.model_copy(update={k: val + eps}), obs_u_ext=obs_u, compute_lag_readouts=False)
        tm = op.rollout(base, segs, params.model_copy(update={k: val - eps}), obs_u_ext=obs_u, compute_lag_readouts=False)
        fd = (float(np.sum(G_sig[1:] * (tp.Sigma0[1:] - tp.Sigma0[0:1]))) - float(np.sum(G_sig[1:] * (tm.Sigma0[1:] - tm.Sigma0[0:1])))) / (2.0 * eps)
        g_adj = float(getattr(vjp, f"grad_{k}"))
        rel = abs(g_adj - fd) / max(abs(fd), 1.0e-12)
        assert rel < 1.0e-7, f"VJP mismatch on {k}: adj={g_adj} fd={fd} rel={rel}"


def test_theta_ref_cache_never_aliases_across_gc_reused_baselines() -> None:
    op_shared = V8TwoStageSTCOperator(V8OperatorConfig(), max_doubling_iters=24, tol=1.0e-12)
    for seed in range(20):
        J, S = _make_hurwitz_system(n=10, seed=1000 + seed)
        base = MOUBaseline.from_generator(J, S, tr_sec=1.5)
        th_shared = op_shared._get_theta_ref(base).copy()
        op_fresh = V8TwoStageSTCOperator(V8OperatorConfig(), max_doubling_iters=24, tol=1.0e-12)
        th_fresh = op_fresh._get_theta_ref(MOUBaseline.from_generator(J, S, tr_sec=1.5))
        assert np.array_equal(th_shared, th_fresh), f"Cache aliasing detected at seed={seed}"
        del base
        gc.collect()


def test_mandatory_patch3_and_v4_invariant2_guards() -> None:
    assert set(MSC_EXCLUDED_OVERLAP_SUBJECTS.keys()) == {"sub-MSC02", "sub-MSC06"}
    for bad in ("sub-MSC02", "sub-MSC06"):
        with pytest.raises(SubjectLeakageError):
            assert_no_leaked_subject(bad)
        with pytest.raises(SubjectLeakageError):
            validate_msc_false_alarm_cohort([bad, "sub-MSC01"])

    valid_msc = get_msc_false_alarm_subjects()
    assert len(valid_msc) == 8
    assert "sub-MSC02" not in valid_msc and "sub-MSC06" not in valid_msc

    with pytest.raises(ValueError, match="average"):
        assert_v4_full_rank_rules({"product": 0.1, "average": 0.2})
    assert_v4_full_rank_rules({"product": 0.1, "receiving": 0.2, "sending": 0.0, "global": 0.0, "local_gain": 0.3})
