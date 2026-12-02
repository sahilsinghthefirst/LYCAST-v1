from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import expm, logm

from brain_rewire.data.adapters import (
    MOUBaseline,
    _empirical_cov_and_fc,
    _empirical_lag_fc,
    _load_standardized_frames,
    fit_mou_generator_and_input_cov,
    fit_msc_group_mou_prior,
)
from brain_rewire.data.atlas import (
    CAST_MAIN_TR_SEC,
    CAST_SUBJECTS,
    DS000201_TR_SEC,
    DS001408_TR_SEC,
    DS001927_TR_SEC,
    DS003037_TR_SEC,
    DS004021_TR_SEC,
    DS005598_TR_SEC,
    DS006693_TR_SEC,
    DS008064_TR_SEC,
    MSC_EXCLUDED_OVERLAP_SUBJECTS,
    assert_no_leaked_subject,
    get_msc_false_alarm_subjects,
    validate_msc_false_alarm_cohort,
)
from brain_rewire.lyapunov.mou_cayley_smith import (
    max_real_eigenvalue,
    mou_sample_at_tr,
    solve_lyapunov_smith_numpy,
    spectral_radius,
)

MODEL_ORDER: tuple[str, ...] = ("var1_diag_q", "mou_ec_diag_q", "mindy", "two_timescale_cayley_smith_mou")
MINDY_B: float = 20.0 / 3.0
MINDY_ROLLOUT_STEPS: int = 4000
MINDY_ROLLOUT_BURNIN: int = 200
MINDY_ROLLOUT_SEED: int = 20260401

_FORBIDDEN_POST_TOKENS: tuple[str, ...] = (
    "RLlearning", "rightlearning", "lefttransfer", "restpost", "sleep_deprived",
    "ses-2_rest", "ses-t1_", "ses-t14_", "ses-2postEEG", "run-02", "run-03",
    "post_schaefer", "CS-D1", "SC-D2",
)


def _assert_pre_only_paths(paths: list[Path], allow_ds007022_ses0: bool = False) -> None:
    for p in paths:
        for tok in _FORBIDDEN_POST_TOKENS:
            if tok in p.name:
                raise RuntimeError(f"Anti-leakage violation: post scan '{p}' forbidden in Suite A!")
        if not allow_ds007022_ses0 and "ses-1_schaefer" in p.name:
            raise RuntimeError(f"Anti-leakage violation: post-training scan '{p}' forbidden in Suite A!")


def _fit_ridge_var1_matrix(
    X_fit: np.ndarray, Y_fit: np.ndarray, tr_sec: float, C0: np.ndarray,
    M_prior: np.ndarray | None = None, ridge_alpha: float = 0.35, max_spectral_radius_M: float = 0.94,
) -> np.ndarray:
    n_samples, n = X_fit.shape
    XtX, XtY = (X_fit.T @ X_fit) / n_samples, (X_fit.T @ Y_fit) / n_samples
    c_max = float(np.max(C0)) if float(np.max(C0)) > 0 else 1.0
    pen_mat = 1.0 + 6.0 * np.exp(-4.0 * (C0 / c_max))
    np.fill_diagonal(pen_mat, 0.20)
    M_pr = np.eye(n, dtype=np.float64) * float(np.exp(-0.35 * tr_sec)) if M_prior is None else np.asarray(M_prior, dtype=np.float64)
    M = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        dp = ridge_alpha * pen_mat[i]
        M[i] = np.linalg.solve(XtX + np.diag(dp), XtY[:, i] + dp * M_pr[i])
    rho = spectral_radius(M)
    if rho >= max_spectral_radius_M:
        M = M * (max_spectral_radius_M / (rho + 1.0e-12))
    return M


def _cov_to_fc_and_lag(Sigma0: np.ndarray, Sigma1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    std = np.sqrt(np.maximum(np.diag(Sigma0), 1.0e-12))
    denom = np.outer(std, std)
    fc0 = np.clip(Sigma0 / denom, -1.0, 1.0)
    np.fill_diagonal(fc0, 1.0)
    return 0.5 * (fc0 + fc0.T), np.clip(Sigma1 / denom, -1.0, 1.0)


def fit_and_predict_var1_diag_q(
    Z_fit: np.ndarray, X_fit: np.ndarray, Y_fit: np.ndarray, tr_sec: float, C0: np.ndarray,
    M_prior: np.ndarray | None = None, ridge_alpha: float = 0.35, max_spectral_radius_M: float = 0.94,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    M = _fit_ridge_var1_matrix(X_fit, Y_fit, tr_sec, C0, M_prior, ridge_alpha, max_spectral_radius_M)
    var_raw = np.var(Y_fit - (X_fit @ M.T), axis=0, ddof=1)
    psd_clip = float(np.sqrt(float(np.sum(np.minimum(var_raw, 0.0) ** 2)) / (float(np.sum(var_raw**2)) + 1.0e-12)))
    Q_diag = np.diag(np.maximum(var_raw, 1.0e-6))
    fit_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    Sigma0 = solve_lyapunov_smith_numpy(M, Q_diag, max_iters=24, tol=1.0e-12, check_stability=False)
    fc0, fc_lag = _cov_to_fc_and_lag(Sigma0, M @ Sigma0)
    pred_sec = time.perf_counter() - t1
    rho = spectral_radius(M)
    return {
        "fc0": fc0, "fc_lag": fc_lag, "param_matrix": M, "param_name": "M",
        "psd_clip_energy_frac": psd_clip, "fit_sec": fit_sec, "predict_sec": pred_sec,
        "strict_stable": bool(rho < 1.0), "stability_metric": float(rho), "stability_metric_name": "spectral_radius_M",
    }


def fit_and_predict_mou_ec_diag_q(
    Z_fit: np.ndarray, X_fit: np.ndarray, Y_fit: np.ndarray, tr_sec: float, C0: np.ndarray,
    M_prior: np.ndarray | None = None, Sigma0_prior: np.ndarray | None = None,
    ridge_alpha: float = 0.35, cov_shrink: float = 0.04, hurwitz_margin: float = 0.08,
    min_eig_M_real: float = 0.08, max_spectral_radius_M: float = 0.94,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    n = X_fit.shape[1]
    M = _fit_ridge_var1_matrix(X_fit, Y_fit, tr_sec, C0, M_prior, ridge_alpha, max_spectral_radius_M)
    min_re = float(np.min(np.real(np.linalg.eigvals(M))))
    if min_re < min_eig_M_real:
        eps_s = min(max((min_eig_M_real - min_re) / (1.0 - min_re + 1.0e-6), 0.0), 0.35)
        M = (1.0 - eps_s) * M + eps_s * np.eye(n, dtype=np.float64)
    J_raw = np.real(logm(M)) / float(tr_sec)
    absc = max_real_eigenvalue(J_raw)
    if absc >= -hurwitz_margin:
        J_raw = J_raw - (absc + hurwitz_margin + 1.0e-3) * np.eye(n, dtype=np.float64)
    Sigma0_emp, _ = _empirical_cov_and_fc(Z_fit)
    Sigma0_reg = (1.0 - cov_shrink) * Sigma0_emp + cov_shrink * (Sigma0_prior if Sigma0_prior is not None else np.diag(np.diag(Sigma0_emp)))
    Sigma0_reg = 0.5 * (Sigma0_reg + Sigma0_reg.T)
    diag_raw = np.diag(-(J_raw @ Sigma0_reg + Sigma0_reg @ J_raw.T))
    psd_clip = float(np.sqrt(float(np.sum(np.minimum(diag_raw, 0.0) ** 2)) / (float(np.sum(diag_raw**2)) + 1.0e-12)))
    baseline = MOUBaseline.from_generator(J_raw, np.diag(np.maximum(diag_raw, 1.0e-6)), tr_sec, C0=C0, hurwitz_margin=hurwitz_margin)
    fit_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    rd = mou_sample_at_tr(baseline.J0, baseline.Sigma_in0, tr_sec=baseline.tr_sec, max_iters=20, tol=1.0e-12)
    pred_sec = time.perf_counter() - t1
    absc_f = max_real_eigenvalue(baseline.J0)
    return {
        "fc0": rd.FC0, "fc_lag": rd.FC_lag, "param_matrix": baseline.J0, "param_name": "J0",
        "psd_clip_energy_frac": psd_clip, "fit_sec": fit_sec, "predict_sec": pred_sec,
        "strict_stable": bool(absc_f < 0.0), "stability_metric": float(absc_f), "stability_metric_name": "max_real_eig_J0",
    }


def _mindy_psi(x: np.ndarray, alpha: np.ndarray, b: float = MINDY_B) -> np.ndarray:
    bx = b * x
    a2 = (alpha * alpha)[None, :] if x.ndim == 2 else (alpha * alpha)
    return np.sqrt(a2 + (bx + 0.5) ** 2) - np.sqrt(a2 + (bx - 0.5) ** 2)


def _soft_threshold(x: np.ndarray, thresh: float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - thresh, 0.0)


def _svt_low_rank(z: np.ndarray, thresh: float, max_rank: int = 20) -> tuple[np.ndarray, int]:
    U, s, Vt = np.linalg.svd(z, full_matrices=False)
    s_thr = np.maximum(s - thresh, 0.0)
    k = int(min(max_rank, np.sum(s_thr > 0.0)))
    return ((U[:, :k] * s_thr[:k][None, :]) @ Vt[:k, :], k) if k > 0 else (np.zeros_like(z), 0)


def _mindy_fista_inner(
    G_PP: np.ndarray, G_PX: np.ndarray, G_PdX: np.ndarray, g_XX: np.ndarray, g_XdX: np.ndarray,
    W_S: np.ndarray, W_L: np.ndarray, d: np.ndarray, lam1: float, lam2: float, lam_nuc: float,
    lam_l2_lr: float, lam_d: float, d_prior: float, n_iters: int = 75, max_rank: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    step = 1.0 / (2.0 * max(float(np.linalg.eigvalsh(G_PP)[-1]), 1.0e-6) + max(lam2, lam_l2_lr) + 1.0e-8)
    W_S, W_L, Z_S, Z_L, d = W_S.copy(), W_L.copy(), W_S.copy(), W_L.copy(), d.copy()
    t_fista, rank_lr = 1.0, 0
    G_PX_T, G_PdX_T, denom_d = G_PX.T, G_PdX.T, g_XX + lam_d + 1.0e-12
    for _ in range(n_iters):
        grad_data = (Z_S + Z_L) @ G_PP - (d[:, None] * G_PX_T) - G_PdX_T
        W_S_new = _soft_threshold(Z_S - step * (grad_data + lam2 * Z_S), step * lam1)
        W_L_new, rank_lr = _svt_low_rank(Z_L - step * (grad_data + lam_l2_lr * Z_L), step * lam_nuc, max_rank)
        d = np.clip((np.sum((W_S_new + W_L_new) * G_PX_T, axis=1) - g_XdX + lam_d * d_prior) / denom_d, 0.05, 2.5)
        diff_S, diff_L = W_S_new - W_S, W_L_new - W_L
        if float(np.sum((Z_S - W_S_new) * diff_S) + np.sum((Z_L - W_L_new) * diff_L)) > 0.0:
            t_next, Z_S, Z_L = 1.0, W_S_new.copy(), W_L_new.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_fista * t_fista))
            beta = (t_fista - 1.0) / t_next
            Z_S, Z_L = W_S_new + beta * diff_S, W_L_new + beta * diff_L
        W_S, W_L, t_fista = W_S_new, W_L_new, t_next
    return W_S, W_L, d, rank_lr


def fit_and_predict_mindy(
    Z_fit: np.ndarray, X_fit: np.ndarray, Y_fit: np.ndarray, tr_sec: float,
    hurwitz_margin: float = 0.05, rollout_steps: int = MINDY_ROLLOUT_STEPS,
    burnin_steps: int = MINDY_ROLLOUT_BURNIN, seed: int = MINDY_ROLLOUT_SEED,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    n_samples, n = X_fit.shape
    dt = float(tr_sec)
    dX_dt = (Y_fit - X_fit) / dt
    lam1, lam2, lam_nuc, lam_d, d_prior = 0.0008, 0.04 + 8.0 / float(max(n_samples, 1)), 0.04, 0.02, 0.35
    alpha = np.full(n, 6.0, dtype=np.float64)
    g_XX, g_XdX = np.mean(X_fit * X_fit, axis=0), np.mean(X_fit * dX_dt, axis=0)
    d = np.clip((-g_XdX + lam_d * d_prior) / (g_XX + lam_d + 1.0e-12), 0.05, 2.5)
    W_S, W_L, rank_lr = np.zeros((n, n)), np.zeros((n, n)), 0

    for outer in range(2):
        P = _mindy_psi(X_fit, alpha)
        G_PP = 0.5 * ((P.T @ P) / float(n_samples) + ((P.T @ P) / float(n_samples)).T)
        G_PX, G_PdX = (P.T @ X_fit) / float(n_samples), (P.T @ dX_dt) / float(n_samples)
        if outer == 0:
            W_ridge = np.linalg.solve(G_PP + (lam2 + 0.03) * np.eye(n), G_PdX + G_PX * d[None, :]).T
            U0, s0, Vt0 = np.linalg.svd(W_ridge, full_matrices=False)
            k0 = min(15, n)
            W_L = (U0[:, :k0] * np.maximum(s0[:k0] - lam_nuc, 0.0)[None, :]) @ Vt0[:k0, :]
            W_S = _soft_threshold(W_ridge - W_L, lam1)
        W_S, W_L, d, rank_lr = _mindy_fista_inner(
            G_PP, G_PX, G_PdX, g_XX, g_XdX, W_S, W_L, d, lam1, lam2, lam_nuc, lam2, lam_d, d_prior, n_iters=75 if outer == 0 else 45
        )
        if outer == 0:
            W_tot_cur = W_S + W_L
            err = (_mindy_psi(X_fit, alpha) @ W_tot_cur.T) - (X_fit * d[None, :]) - dX_dt
            best_loss, step_a = 0.5 * float(np.mean(err * err)), 8.0
            for _ in range(5):
                bx, a2 = MINDY_B * X_fit, (alpha * alpha)[None, :]
                dP_da = alpha[None, :] * (1.0 / np.sqrt(a2 + (bx + 0.5) ** 2) - 1.0 / np.sqrt(a2 + (bx - 0.5) ** 2))
                grad_a = np.sum(((err @ W_tot_cur) / float(n_samples)) * dP_da, axis=0) + 1.0e-4 * (alpha - 6.0)
                cand_a = np.clip(alpha - step_a * (grad_a / max(float(np.max(np.abs(grad_a))) + 1.0e-12, 0.05)), 2.0, 16.0)
                err_c = (_mindy_psi(X_fit, cand_a) @ W_tot_cur.T) - (X_fit * d[None, :]) - dX_dt
                c_loss = 0.5 * float(np.mean(err_c * err_c))
                if c_loss < best_loss:
                    alpha, err, best_loss = cand_a, err_c, c_loss
                else:
                    step_a *= 0.5

    W = W_S + W_L
    psi0_p = MINDY_B / np.sqrt(alpha * alpha + 0.25)
    J_lin = W * psi0_p[None, :] - np.diag(d)
    absc = max_real_eigenvalue(J_lin)
    stability_shift = 0.0
    if absc >= -hurwitz_margin:
        stability_shift = float(absc + hurwitz_margin + 1.0e-3)
        d = d + stability_shift
        J_lin = W * psi0_p[None, :] - np.diag(d)
        absc = max_real_eigenvalue(J_lin)

    var_raw = np.var(Y_fit - (X_fit + dt * (_mindy_psi(X_fit, alpha) @ W.T - X_fit * d[None, :])), axis=0, ddof=1)
    psd_clip = float(np.sqrt(float(np.sum(np.minimum(var_raw, 0.0) ** 2)) / (float(np.sum(var_raw**2)) + 1.0e-12)))
    sigma_step = np.sqrt(np.maximum(var_raw, 1.0e-6))
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    rho_em = spectral_radius(np.eye(n) + dt * J_lin)
    n_sub = 1 if (rho_em < 0.96 and dt * float(np.max(d)) < 1.0) else min(max(2, int(np.ceil(max(dt * float(np.max(d)) / 0.5, dt / 0.4)))), 16)
    dt_sub, sig_c = dt / float(n_sub), np.ascontiguousarray(sigma_step / np.sqrt(float(n_sub)), dtype=np.float64)
    rng = np.random.default_rng(seed)
    X_sim = np.empty((rollout_steps, n), dtype=np.float64)
    x, a2 = np.zeros(n, dtype=np.float64), alpha * alpha
    W_c, d_c = np.ascontiguousarray(W, dtype=np.float64), np.ascontiguousarray(d, dtype=np.float64)
    for step_idx in range(burnin_steps + rollout_steps):
        for _ in range(n_sub):
            bx = MINDY_B * x
            psi_x = np.sqrt(a2 + (bx + 0.5) ** 2) - np.sqrt(a2 + (bx - 0.5) ** 2)
            x = x + dt_sub * (W_c @ psi_x - d_c * x) + sig_c * rng.standard_normal(n)
        if step_idx >= burnin_steps:
            X_sim[step_idx - burnin_steps] = x
    _, fc0 = _empirical_cov_and_fc(X_sim)
    fc_lag = _empirical_lag_fc(X_sim[:-1], X_sim[1:])
    pred_sec = time.perf_counter() - t1
    return {
        "fc0": fc0, "fc_lag": fc_lag, "param_matrix": W, "param_name": "W",
        "psd_clip_energy_frac": psd_clip, "fit_sec": fit_sec, "predict_sec": pred_sec,
        "strict_stable": bool(absc < 0.0), "stability_metric": float(absc), "stability_metric_name": "max_real_eig_J_lin",
        "mindy_alpha_mean": float(np.mean(alpha)), "mindy_alpha_std": float(np.std(alpha)),
        "mindy_ws_zero_frac": float(np.mean(np.abs(W_S) <= 1.0e-12)), "mindy_wl_rank": int(rank_lr),
        "mindy_stability_shift": stability_shift, "mindy_n_sub": int(n_sub),
    }


def fit_and_predict_two_timescale_mou(
    Z_fit: np.ndarray, X_fit: np.ndarray, Y_fit: np.ndarray, tr_sec: float, C0: np.ndarray,
    M_prior: np.ndarray | None = None, Sigma0_prior: np.ndarray | None = None,
    ridge_alpha: float = 0.35, cov_shrink: float = 0.04, hurwitz_margin: float = 0.08,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    baseline, _, psd_clip = fit_mou_generator_and_input_cov(
        Z_fit, X_fit, Y_fit, tr_sec, C0, M_prior, Sigma0_prior, ridge_alpha, cov_shrink, hurwitz_margin
    )
    fit_sec = time.perf_counter() - t0
    t1 = time.perf_counter()
    rd = mou_sample_at_tr(baseline.J0, baseline.Sigma_in0, tr_sec=baseline.tr_sec, max_iters=20, tol=1.0e-12)
    pred_sec = time.perf_counter() - t1
    absc = max_real_eigenvalue(baseline.J0)
    _, L0_off = baseline.get_subtr_sqrt_factors()
    return {
        "fc0": rd.FC0, "fc_lag": rd.FC_lag, "param_matrix": baseline.J0, "param_name": "J0",
        "subtr_L0_off": L0_off, "psd_clip_energy_frac": float(psd_clip),
        "fit_sec": fit_sec, "predict_sec": pred_sec, "strict_stable": bool(absc < 0.0),
        "stability_metric": float(absc), "stability_metric_name": "max_real_eig_J0",
    }


def evaluate_model_readouts(
    fc_mod: np.ndarray, fclag_mod: np.ndarray, fc_emp: np.ndarray, fclag_emp: np.ndarray, primary_edge: tuple[int, int] = (23, 126)
) -> dict[str, Any]:
    n = fc_emp.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    r_wb = float(np.corrcoef(fc_mod[iu, ju], fc_emp[iu, ju])[0, 1])
    mask_off = ~np.eye(n, dtype=bool)
    r_lag = float(np.corrcoef(fclag_mod[mask_off], fclag_emp[mask_off])[0, 1])
    n_hemi = min(100, n // 2)
    h_diffs = np.array([fc_mod[i, i + 100] - fc_emp[i, i + 100] for i in range(n_hemi) if i + 100 < n], dtype=np.float64)
    h_mae, h_signed = float(np.mean(np.abs(h_diffs))), float(np.mean(h_diffs))
    pi, pj = primary_edge
    pe_emp, pe_mod = float(fc_emp[pi, pj]), float(fc_mod[pi, pj])
    return {
        "heldout_fc0_r": round(r_wb, 4), "homotopic_mae": round(h_mae, 4),
        "homotopic_signed_err": round(h_signed, 4), "heldout_fc_lag_r": round(r_lag, 4),
        "primary_edge_emp": round(pe_emp, 4), "primary_edge_mod": round(pe_mod, 4),
        "primary_edge_abs_err": round(abs(pe_mod - pe_emp), 4),
        "gate_pass": bool((r_wb >= 0.85) and (h_mae <= 0.08)),
    }


def _agg_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4), "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4), "median": round(float(np.median(arr)), 4),
        "std": round(float(np.std(arr, ddof=0)), 4),
    }


@dataclass
class ArmTaskSpec:
    arm_key: str
    version: str
    cohort: str
    arm: str
    tr_sec: float
    split_type: str
    primary_edge: tuple[int, int]
    ridge_alpha: float
    cov_shrink: float
    use_msc_prior: bool
    subject_splits: list[tuple[str, list[str], tuple[float, float] | None, list[str], tuple[float, float] | None]]


@dataclass
class FingerprintSubjectTask:
    cohort_key: str
    subject: str
    tr_sec: float
    ses1_paths: list[str]
    ses2_paths: list[str]


def build_25_arm_inventory() -> list[ArmTaskSpec]:
    arms: list[ArmTaskSpec] = []
    for sub in CAST_SUBJECTS:
        sdir = Path("data/parcellated/ds002766") / sub
        loc = json.loads((sdir / "precast_motor_localizer.json").read_text(encoding="utf-8"))
        pe = (int(loc["schaefer200"]["primary_edge"][0]), int(loc["schaefer200"]["primary_edge"][1]))
        pre_paths = [p for p in sorted(sdir.glob("ses-*_schaefer200.npz")) if str(np.load(p, allow_pickle=True)["condition"]) == "pre"]
        _assert_pre_only_paths(pre_paths)
        mid = len(pre_paths) // 2
        arms.append(ArmTaskSpec(f"ds002766/{sub}", "V4", "ds002766", sub, float(CAST_MAIN_TR_SEC[sub]), "cross_session_pre_split_half", pe, 0.25, 0.06, True, [(sub, [str(p) for p in pre_paths[:mid]], None, [str(p) for p in pre_paths[mid:]], None)]))

    for grp in ("Braille", "Music", "Control"):
        splits, has_cross = [], False
        for sdir in sorted(p for p in (Path("data/parcellated/ds007022") / grp).iterdir() if p.is_dir()):
            p_0, p_pre = sdir / "ses-0_schaefer200.npz", sdir / "ses-pre_schaefer200.npz"
            if not p_0.exists():
                continue
            if p_pre.exists():
                _assert_pre_only_paths([p_pre, p_0], allow_ds007022_ses0=True)
                splits.append((sdir.name, [str(p_pre)], None, [str(p_0)], None))
                has_cross = True
            else:
                _assert_pre_only_paths([p_0], allow_ds007022_ses0=True)
                splits.append((sdir.name, [str(p_0)], (0.0, 0.5), [str(p_0)], (0.5, 1.0)))
        arms.append(ArmTaskSpec(f"ds007022/{grp}", "V4", "ds007022", grp, 1.41, "cross_week_pre_to_ses0" if has_cross else "within_scan_split_half", (23, 126), 0.35, 0.04, False, splits))

    sci_root = Path("data/parcellated/scidata2025_rtms")
    sci_by_arm: dict[str, list[tuple[str, Path]]] = {}
    for rec in json.loads((sci_root / "manifest_scidata2025.json").read_text(encoding="utf-8")).get("subjects", []):
        p_pre = sci_root / rec["subject"] / "pre_schaefer200.npz"
        if p_pre.exists():
            _assert_pre_only_paths([p_pre])
            sci_by_arm.setdefault(rec["arm"], []).append((rec["subject"], p_pre))
    for arm_lbl in sorted(sci_by_arm.keys()):
        arms.append(ArmTaskSpec(f"scidata2025_rtms/{arm_lbl}", "V4", "scidata2025_rtms", arm_lbl, 2.0, "within_scan_split_half", (23, 126), 0.35, 0.04, False, [(s, [str(p)], (0.0, 0.5), [str(p)], (0.5, 1.0)) for s, p in sci_by_arm[arm_lbl]]))

    d5598_root = Path("data/v6_parcellated/ds005598")
    qc_5598 = [r["subject"] for r in json.loads((d5598_root / "manifest_ds005598.json").read_text(encoding="utf-8")).get("subjects", []) if r.get("qc_pass", False)]
    for arm_lbl, rk in (("rest", "ses-01_rest"), ("reward_motor", "ses-01_RLbaseline"), ("visuomotor_rot", "ses-02_rightbaseline")):
        splits = []
        for sub in qc_5598:
            assert_no_leaked_subject(sub)
            p = d5598_root / sub / f"{rk}_schaefer200.npz"
            if p.exists():
                _assert_pre_only_paths([p])
                splits.append((sub, [str(p)], (0.0, 0.5), [str(p)], (0.5, 1.0)))
        arms.append(ArmTaskSpec(f"ds005598/{arm_lbl}", "V6", "ds005598", arm_lbl, float(DS005598_TR_SEC), "within_scan_split_half", (23, 126), 0.35, 0.04, False, splits))

    d6693_root = Path("data/v6_parcellated/ds006693")
    d6_ent = []
    for rec in json.loads((d6693_root / "manifest_ds006693.json").read_text(encoding="utf-8")).get("subjects", []):
        if not rec.get("qc_pass", False):
            continue
        assert_no_leaked_subject(rec["subject"])
        p_d0 = d6693_root / rec["subject"] / "ses-D0_schaefer200.npz"
        if p_d0.exists():
            _assert_pre_only_paths([p_d0])
            d6_ent.append((rec["group"], rec["subject"], p_d0))
    for arm_lbl, sp_list in (("aOFC", [(s, p) for a, s, p in d6_ent if a == "aOFC"]), ("pOFC", [(s, p) for a, s, p in d6_ent if a == "pOFC"]), ("all_D0_sham_pool", [(s, p) for _, s, p in d6_ent])):
        arms.append(ArmTaskSpec(f"ds006693/{arm_lbl}", "V6", "ds006693", arm_lbl, float(DS006693_TR_SEC), "within_scan_split_half", (174, 169) if arm_lbl == "aOFC" else (171, 169), 0.35, 0.04, False, [(s, [str(p)], (0.0, 0.5), [str(p)], (0.5, 1.0)) for s, p in sp_list]))

    for ds, arm_lbl, tr_s, pre_r in (("ds008064", "trd_rtms", float(DS008064_TR_SEC), "ses-1_rest"), ("ds001927", "fro", float(DS001927_TR_SEC), "ses-fro_restpre"), ("ds001927", "occ", float(DS001927_TR_SEC), "ses-occ_restpre"), ("ds001927", "ctr", float(DS001927_TR_SEC), "ses-ctr_restpre"), ("ds000201", "full_sleep", float(DS000201_TR_SEC), "full_sleep_rest")):
        root = Path("data/v7_parcellated") / ds
        splits = []
        for rec in json.loads((root / f"manifest_{ds}.json").read_text(encoding="utf-8")).get("subjects", []):
            if not rec.get("qc_pass", False):
                continue
            assert_no_leaked_subject(rec["subject"])
            p = root / rec["subject"] / f"{pre_r}_schaefer200.npz"
            if p.exists():
                _assert_pre_only_paths([p])
                splits.append((rec["subject"], [str(p)], (0.0, 0.5), [str(p)], (0.5, 1.0)))
        arms.append(ArmTaskSpec(f"{ds}/{arm_lbl}", "V7", ds, arm_lbl, tr_s, "within_scan_split_half", (23, 126), 0.35, 0.04, False, splits))

    for ds, arm_lbl, af, tr_s, pre_r, pe in (("ds003037", "active_rtms", "active_rtms", float(DS003037_TR_SEC), "ses-t0_rest", (67, 50)), ("ds003037", "sham_rtms", "sham_rtms", float(DS003037_TR_SEC), "ses-t0_rest", (67, 50)), ("ds001408", "active_nf", "active_nf", float(DS001408_TR_SEC), "ses-1preEEG_rest", (187, 166)), ("ds001408", "sham_nf", "sham_nf", float(DS001408_TR_SEC), "ses-1preEEG_rest", (187, 166)), ("ds004021", "visuomotor_adapt", "visuomotor_adapt", float(DS004021_TR_SEC), "ses-01_rest_run-01", (25, 125))):
        root = Path("data/v8_parcellated") / ds
        splits = []
        for rec in json.loads((root / "ingest_qc_manifest.json").read_text(encoding="utf-8")).get("subjects", []):
            sid = rec["subject"]
            assert_no_leaked_subject(sid)
            if not rec.get("qc_pass", False) or rec.get("arm") != af:
                continue
            p = root / sid / f"{pre_r}_schaefer200.npz"
            if p.exists():
                _assert_pre_only_paths([p])
                splits.append((sid, [str(p)], (0.0, 0.5), [str(p)], (0.5, 1.0)))
        arms.append(ArmTaskSpec(f"{ds}/{arm_lbl}", "V8", ds, arm_lbl, tr_s, "within_scan_split_half", pe, 0.35, 0.04, False, splits))
    assert len(arms) == 25
    return arms


def _load_reference_v4_v8_reports() -> dict[str, dict[str, float]]:
    def _pick(s: dict[str, Any]) -> dict[str, float]:
        return {"fc0_r": float(s["heldout_whole_brain_fc0_r"]), "homo_mae": float(s["heldout_homotopic_mean_abs_err"]), "fc_lag_r": float(s["heldout_fc_lag_r"]), "psd_clip": float(s["psd_clip_energy_frac"])}
    refs: dict[str, dict[str, float]] = {}
    r4 = json.loads(Path("results/v4/e2/v4_e2_adapters_report.json").read_text(encoding="utf-8"))
    for s in r4["ds002766"]["subjects"]:
        refs[f"ds002766/{s['subject']}"] = _pick(s)
    for k, s in r4["ds007022"]["arm_group_heldout"].items():
        refs[f"ds007022/{k}"] = _pick(s)
    for k, s in r4["scidata2025"]["arm_group_heldout"].items():
        refs[f"scidata2025_rtms/{k}"] = _pick(s)
    r6 = json.loads(Path("results/v6/e2/v6_e2_adapters_report.json").read_text(encoding="utf-8"))
    for k, s in r6["ds005598"]["arm_group_heldout"].items():
        refs[f"ds005598/{k}"] = _pick(s)
    for k, s in r6["ds006693"]["arm_group_heldout"].items():
        refs[f"ds006693/{k}"] = _pick(s)
    for p in ("results/v7/e2/v7_e2_adapters_report.json", "results/v8/e2/v8_e2_adapters_report.json"):
        for k, s in json.loads(Path(p).read_text(encoding="utf-8"))["arm_group_heldout"].items():
            refs[k] = _pick(s)
    return refs


_WORKER_CTX: dict[str, Any] = {}


def _init_worker(C0_200: np.ndarray, J_group: np.ndarray, Sigma0_group: np.ndarray) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _WORKER_CTX.update({"C0_200": C0_200, "J_group": J_group, "Sigma0_group": Sigma0_group})


def _run_single_arm_worker(spec: ArmTaskSpec) -> tuple[str, dict[str, Any]]:
    C0_200, J_group, Sigma0_group = _WORKER_CTX["C0_200"], _WORKER_CTX["J_group"], _WORKER_CTX["Sigma0_group"]
    zf_l, xf_l, yf_l, zt_l, xt_l, yt_l = [], [], [], [], [], []
    for _, fp, fs, tp, ts in spec.subject_splits:
        zf, xf, yf = _load_standardized_frames([Path(p) for p in fp], 200, 1, fs)
        zt, xt, yt = _load_standardized_frames([Path(p) for p in tp], 200, 1, ts)
        zf_l.append(zf); xf_l.append(xf); yf_l.append(yf)
        zt_l.append(zt); xt_l.append(xt); yt_l.append(yt)
    Z_fit, X_fit, Y_fit = np.vstack(zf_l), np.vstack(xf_l), np.vstack(yf_l)
    Z_test, X_test, Y_test = np.vstack(zt_l), np.vstack(xt_l), np.vstack(yt_l)
    _, fc_emp = _empirical_cov_and_fc(Z_test)
    fclag_emp = _empirical_lag_fc(X_test, Y_test)
    M_pr = expm(J_group * spec.tr_sec) if spec.use_msc_prior else None
    S0_pr = Sigma0_group if spec.use_msc_prior else None

    outputs = {
        "var1_diag_q": fit_and_predict_var1_diag_q(Z_fit, X_fit, Y_fit, spec.tr_sec, C0_200, M_pr, spec.ridge_alpha),
        "mou_ec_diag_q": fit_and_predict_mou_ec_diag_q(Z_fit, X_fit, Y_fit, spec.tr_sec, C0_200, M_pr, S0_pr, spec.ridge_alpha, spec.cov_shrink),
        "mindy": fit_and_predict_mindy(Z_fit, X_fit, Y_fit, spec.tr_sec, seed=MINDY_ROLLOUT_SEED),
        "two_timescale_cayley_smith_mou": fit_and_predict_two_timescale_mou(Z_fit, X_fit, Y_fit, spec.tr_sec, C0_200, M_pr, S0_pr, spec.ridge_alpha, spec.cov_shrink),
    }
    model_reports: dict[str, Any] = {}
    for mname in MODEL_ORDER:
        out = outputs[mname]
        rec = {
            **evaluate_model_readouts(out["fc0"], out["fc_lag"], fc_emp, fclag_emp, spec.primary_edge),
            "psd_clip_energy_frac": round(float(out["psd_clip_energy_frac"]), 6),
            "fit_sec": round(float(out["fit_sec"]), 4), "predict_sec": round(float(out["predict_sec"]), 4),
            "strict_stable": bool(out["strict_stable"]), out["stability_metric_name"]: round(float(out["stability_metric"]), 4),
        }
        if mname == "mindy":
            rec.update({
                "mindy_alpha_mean": round(float(out["mindy_alpha_mean"]), 4),
                "mindy_ws_zero_frac": round(float(out["mindy_ws_zero_frac"]), 4),
                "mindy_wl_rank": int(out["mindy_wl_rank"]),
                "mindy_stability_shift": round(float(out["mindy_stability_shift"]), 4),
                "mindy_n_sub": int(out["mindy_n_sub"]),
            })
        model_reports[mname] = rec
    return spec.arm_key, {
        "arm_key": spec.arm_key, "version": spec.version, "cohort": spec.cohort, "arm": spec.arm,
        "tr_sec": spec.tr_sec, "split_type": spec.split_type, "n_subjects": len(spec.subject_splits),
        "n_fit_frames": int(len(Z_fit)), "n_test_frames": int(len(Z_test)),
        "primary_edge": list(spec.primary_edge), "models": model_reports,
    }


def _run_fingerprint_subject_worker(task: FingerprintSubjectTask) -> dict[str, Any]:
    C0_200 = _WORKER_CTX["C0_200"]
    iu, ju = np.triu_indices(200, k=1)
    mask_off = ~np.eye(200, dtype=bool)
    per_ses = []
    for s_idx, p_list in enumerate((task.ses1_paths, task.ses2_paths)):
        Z, X, Y = _load_standardized_frames([Path(p) for p in p_list], 200, 1)
        _, fc_emp = _empirical_cov_and_fc(Z)
        outs = {
            "var1_diag_q": fit_and_predict_var1_diag_q(Z, X, Y, task.tr_sec, C0_200, None, 0.45),
            "mou_ec_diag_q": fit_and_predict_mou_ec_diag_q(Z, X, Y, task.tr_sec, C0_200, None, None, 0.45, 0.10),
            "mindy": fit_and_predict_mindy(Z, X, Y, task.tr_sec, seed=MINDY_ROLLOUT_SEED + s_idx),
            "two_timescale_cayley_smith_mou": fit_and_predict_two_timescale_mou(Z, X, Y, task.tr_sec, C0_200, None, None, 0.45, 0.10),
        }
        ses_pack: dict[str, Any] = {"n_frames": int(len(Z)), "emp_fc0_vec": fc_emp[iu, ju].astype(np.float32), "models": {}}
        for mname in MODEL_ORDER:
            o = outs[mname]
            p_vec = o["param_matrix"][mask_off].astype(np.float32)
            entry = {
                "fc0_vec": o["fc0"][iu, ju].astype(np.float32), "param_vec": p_vec,
                "param_name": o["param_name"], "fit_sec": float(o["fit_sec"]),
                "psd_clip_energy_frac": float(o["psd_clip_energy_frac"]), "strict_stable": bool(o["strict_stable"]),
            }
            if mname == "two_timescale_cayley_smith_mou":
                l0_vec = o["subtr_L0_off"][iu, ju].astype(np.float32)
                joint_vec = np.concatenate([(p_vec - np.mean(p_vec)) / (float(np.std(p_vec)) + 1e-12), (l0_vec - np.mean(l0_vec)) / (float(np.std(l0_vec)) + 1e-12)])
                entry["two_timescale_joint_vec"] = joint_vec.astype(np.float32)
            ses_pack["models"][mname] = entry
        per_ses.append(ses_pack)
    return {"cohort_key": task.cohort_key, "subject": task.subject, "ses1": per_ses[0], "ses2": per_ses[1]}


def _compute_fingerprint_metrics(vecs_s1: np.ndarray, vecs_s2: np.ndarray) -> dict[str, float]:
    n_sub = vecs_s1.shape[0]
    a, b = vecs_s1.astype(np.float64), vecs_s2.astype(np.float64)
    a = (a - a.mean(axis=1, keepdims=True)) / np.maximum(np.linalg.norm(a - a.mean(axis=1, keepdims=True), axis=1, keepdims=True), 1.0e-12)
    b = (b - b.mean(axis=1, keepdims=True)) / np.maximum(np.linalg.norm(b - b.mean(axis=1, keepdims=True), axis=1, keepdims=True), 1.0e-12)
    sim = a @ b.T
    idx = np.arange(n_sub)
    acc1, acc2 = float(np.mean(np.argmax(sim, axis=1) == idx)), float(np.mean(np.argmax(sim, axis=0) == idx))
    within_r, between_r = float(np.mean(np.diag(sim))), float(np.mean(sim[~np.eye(n_sub, dtype=bool)]))
    return {
        "id_acc": round(0.5 * (acc1 + acc2), 4), "id_acc_s1_to_s2": round(acc1, 4),
        "id_acc_s2_to_s1": round(acc2, 4), "within_r": round(within_r, 4),
        "between_r": round(between_r, 4), "delta_r": round(within_r - between_r, 4),
    }


def build_fingerprinting_tasks() -> tuple[dict[str, dict[str, Any]], list[FingerprintSubjectTask]]:
    cohort_meta, tasks = {}, []
    msc_subs = validate_msc_false_alarm_cohort(get_msc_false_alarm_subjects())
    msc_valid = []
    for sub in msc_subs:
        assert_no_leaked_subject(sub)
        s_paths = sorted((Path("data/parcellated/ds000224") / sub).glob("ses-func*_schaefer200.npz"))
        _assert_pre_only_paths(s_paths)
        mid = len(s_paths) // 2
        msc_valid.append(sub)
        tasks.append(FingerprintSubjectTask("MSC_patch3", sub, 2.2, [str(p) for p in s_paths[:mid]], [str(p) for p in s_paths[mid:]]))
    cohort_meta["MSC_patch3"] = {
        "cohort": "ds000224_MSC_Patch3", "session_1": "first_half_sessions", "session_2": "second_half_sessions",
        "tr_sec": 2.2, "n_subjects": len(msc_valid), "subjects": msc_valid,
        "patch3_excluded_verified": sorted(MSC_EXCLUDED_OVERLAP_SUBJECTS.keys()),
    }
    for ck, root, mfile, s1, s2, tr_s in [
        ("ds005598", Path("data/v6_parcellated/ds005598"), "manifest_ds005598.json", "ses-01_RLbaseline", "ses-02_rightbaseline", float(DS005598_TR_SEC)),
        ("ds004021", Path("data/v8_parcellated/ds004021"), "ingest_qc_manifest.json", "ses-01_rest_run-01", "ses-02_rest_run-01", float(DS004021_TR_SEC)),
    ]:
        subs = []
        for rec in json.loads((root / mfile).read_text(encoding="utf-8")).get("subjects", []):
            if not rec.get("qc_pass", False):
                continue
            sub = rec["subject"]
            assert_no_leaked_subject(sub)
            p1, p2 = root / sub / f"{s1}_schaefer200.npz", root / sub / f"{s2}_schaefer200.npz"
            if p1.exists() and p2.exists():
                _assert_pre_only_paths([p1, p2])
                subs.append(sub)
                tasks.append(FingerprintSubjectTask(ck, sub, tr_s, [str(p1)], [str(p2)]))
        cohort_meta[ck] = {"cohort": ck, "session_1": s1, "session_2": s2, "tr_sec": tr_s, "n_subjects": len(subs), "subjects": subs, "patch3_excluded_verified": True}
    return cohort_meta, tasks


def run_suite_a_benchmark(
    output_path: str | Path = "results/benchmarks/suite_a_vbt_baselines.json",
    max_workers: int = 6,
) -> dict[str, Any]:
    max_workers = max(1, min(int(max_workers), 20))
    t_start = time.perf_counter()
    validate_msc_false_alarm_cohort(get_msc_false_alarm_subjects())
    group_prior = fit_msc_group_mou_prior(n_cortical=200, msc_cache_root="data/parcellated/ds000224", atlas_dir="data/atlases")
    C0_200 = np.asarray(group_prior["C0_200"], dtype=np.float64)
    J_group = np.asarray(group_prior["J_group"], dtype=np.float64)
    Sigma0_group = np.asarray(group_prior["Sigma0_group"], dtype=np.float64)

    arm_specs = build_25_arm_inventory()
    ref_reports = _load_reference_v4_v8_reports()
    fp_cohort_meta, fp_tasks = build_fingerprinting_tasks()

    per_arm_unordered: dict[str, dict[str, Any]] = {}
    fp_results: dict[str, dict[str, dict[str, Any]]] = {k: {} for k in fp_cohort_meta}
    with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker, initargs=(C0_200, J_group, Sigma0_group)) as pool:
        for fut in as_completed([pool.submit(_run_single_arm_worker, sp) for sp in arm_specs]):
            k, v = fut.result()
            per_arm_unordered[k] = v
        for fut in as_completed([pool.submit(_run_fingerprint_subject_worker, t) for t in fp_tasks]):
            r = fut.result()
            fp_results[r["cohort_key"]][r["subject"]] = r

    per_arm, max_fc0_d, max_mae_d, max_lag_d, all_ref_match = {}, 0.0, 0.0, 0.0, True
    for sp in arm_specs:
        arm_res = per_arm_unordered[sp.arm_key]
        ours = arm_res["models"]["two_timescale_cayley_smith_mou"]
        if sp.arm_key in ref_reports:
            ref = ref_reports[sp.arm_key]
            d_fc0, d_mae, d_lag = abs(ours["heldout_fc0_r"] - ref["fc0_r"]), abs(ours["homotopic_mae"] - ref["homo_mae"]), abs(ours["heldout_fc_lag_r"] - ref["fc_lag_r"])
            max_fc0_d, max_mae_d, max_lag_d = max(max_fc0_d, d_fc0), max(max_mae_d, d_mae), max(max_lag_d, d_lag)
            ok = (d_fc0 <= 5.0e-4) and (d_mae <= 5.0e-4) and (d_lag <= 5.0e-4)
            all_ref_match = all_ref_match and ok
            arm_res["reference_v4_v8_e2_check"] = {
                "ref_fc0_r": ref["fc0_r"], "abs_diff_fc0_r": round(d_fc0, 6),
                "ref_homotopic_mae": ref["homo_mae"], "abs_diff_homotopic_mae": round(d_mae, 6),
                "ref_fc_lag_r": ref["fc_lag_r"], "abs_diff_fc_lag_r": round(d_lag, 6), "exact_match": ok,
            }
        per_arm[sp.arm_key] = arm_res

    summary_25_arms = {}
    for mname in MODEL_ORDER:
        ml = [per_arm[sp.arm_key]["models"][mname] for sp in arm_specs]
        fs, ps = [r["fit_sec"] for r in ml], [r["predict_sec"] for r in ml]
        np_g = sum(1 for r in ml if r["gate_pass"])
        summary_25_arms[mname] = {
            "heldout_fc0_r": _agg_stats([r["heldout_fc0_r"] for r in ml]),
            "homotopic_mae": _agg_stats([r["homotopic_mae"] for r in ml]),
            "homotopic_signed_err": _agg_stats([r["homotopic_signed_err"] for r in ml]),
            "heldout_fc_lag_r": _agg_stats([r["heldout_fc_lag_r"] for r in ml]),
            "psd_clip_energy_frac": _agg_stats([r["psd_clip_energy_frac"] for r in ml]),
            "fit_sec": {**_agg_stats(fs), "total": round(float(np.sum(fs)), 4)},
            "predict_sec": {**_agg_stats(ps), "total": round(float(np.sum(ps)), 4)},
            "n_arms_pass_gate": int(np_g), "n_arms_total": len(arm_specs),
            "pass_rate_str": f"{np_g}/{len(arm_specs)}",
            "n_arms_strict_stable": int(sum(1 for r in ml if r["strict_stable"])),
        }

    fp_cohorts_report = {}
    for ckey, meta in fp_cohort_meta.items():
        subs, c_res = meta["subjects"], fp_results[ckey]
        emp_fp = _compute_fingerprint_metrics(np.stack([c_res[s]["ses1"]["emp_fc0_vec"] for s in subs]), np.stack([c_res[s]["ses2"]["emp_fc0_vec"] for s in subs]))
        models_fp = {}
        for mname in MODEL_ORDER:
            m_fc = _compute_fingerprint_metrics(np.stack([c_res[s]["ses1"]["models"][mname]["fc0_vec"] for s in subs]), np.stack([c_res[s]["ses2"]["models"][mname]["fc0_vec"] for s in subs]))
            m_par = _compute_fingerprint_metrics(np.stack([c_res[s]["ses1"]["models"][mname]["param_vec"] for s in subs]), np.stack([c_res[s]["ses2"]["models"][mname]["param_vec"] for s in subs]))
            entry = {
                "id_acc_fc0": m_fc["id_acc"], "id_acc_params": m_par["id_acc"],
                "fc0": m_fc, "params": {"param_matrix": c_res[subs[0]]["ses1"]["models"][mname]["param_name"], **m_par},
                "mean_fit_sec": round(float(np.mean([c_res[s][ses]["models"][mname]["fit_sec"] for s in subs for ses in ("ses1", "ses2")])), 4),
                "mean_psd_clip_energy_frac": round(float(np.mean([c_res[s][ses]["models"][mname]["psd_clip_energy_frac"] for s in subs for ses in ("ses1", "ses2")])), 6),
                "all_strict_stable": bool(all(c_res[s][ses]["models"][mname]["strict_stable"] for s in subs for ses in ("ses1", "ses2"))),
            }
            if mname == "two_timescale_cayley_smith_mou":
                m_j = _compute_fingerprint_metrics(np.stack([c_res[s]["ses1"]["models"][mname]["two_timescale_joint_vec"] for s in subs]), np.stack([c_res[s]["ses2"]["models"][mname]["two_timescale_joint_vec"] for s in subs]))
                entry["two_timescale_joint_params"] = {"param_matrix": "J0_offdiag+L0_offdiag", **m_j}
            models_fp[mname] = entry
        fp_cohorts_report[ckey] = {
            **meta, "mean_ses1_frames": round(float(np.mean([c_res[s]["ses1"]["n_frames"] for s in subs])), 1),
            "mean_ses2_frames": round(float(np.mean([c_res[s]["ses2"]["n_frames"] for s in subs])), 1),
            "empirical_fc0_reference": emp_fp, "models": models_fp,
        }

    ckeys = list(fp_cohort_meta.keys())
    weights = np.array([fp_cohort_meta[k]["n_subjects"] for k in ckeys], dtype=np.float64)
    fp_summary = {}
    for mname in MODEL_ORDER:
        af = [fp_cohorts_report[k]["models"][mname]["id_acc_fc0"] for k in ckeys]
        ap_ = [fp_cohorts_report[k]["models"][mname]["id_acc_params"] for k in ckeys]
        es = {
            "macro_mean_id_acc_fc0": round(float(np.mean(af)), 4), "weighted_mean_id_acc_fc0": round(float(np.average(af, weights=weights)), 4),
            "macro_mean_id_acc_params": round(float(np.mean(ap_)), 4), "weighted_mean_id_acc_params": round(float(np.average(ap_, weights=weights)), 4),
            "macro_mean_fc0_delta_r": round(float(np.mean([fp_cohorts_report[k]["models"][mname]["fc0"]["delta_r"] for k in ckeys])), 4),
            "macro_mean_params_delta_r": round(float(np.mean([fp_cohorts_report[k]["models"][mname]["params"]["delta_r"] for k in ckeys])), 4),
        }
        if mname == "two_timescale_cayley_smith_mou":
            aj = [fp_cohorts_report[k]["models"][mname]["two_timescale_joint_params"]["id_acc"] for k in ckeys]
            es["macro_mean_id_acc_two_timescale_joint"] = round(float(np.mean(aj)), 4)
            es["weighted_mean_id_acc_two_timescale_joint"] = round(float(np.average(aj, weights=weights)), 4)
            es["macro_mean_two_timescale_joint_delta_r"] = round(float(np.mean([fp_cohorts_report[k]["models"][mname]["two_timescale_joint_params"]["delta_r"] for k in ckeys])), 4)
        fp_summary[mname] = es

    report = {
        "benchmark": "Phase 4.1 — Suite A: 25-Arm Apples-to-Apples Virtual Brain Twin Baseline Benchmark",
        "anti_leakage_invariants": {
            "pre_intervention_only": True, "zero_post_intervention_scans_opened": True,
            "patch3_msc_cohort_validated": True, "patch3_excluded_subjects": sorted(MSC_EXCLUDED_OVERLAP_SUBJECTS.keys()),
            "ds004101_excluded_pre_freeze": True, "fingerprinting_independent_per_subject_session": True,
        },
        "models": list(MODEL_ORDER),
        "model_descriptions": {
            "var1_diag_q": "Discrete-time ridge VAR(1) x_{t+1}=M x_t + eps_t with strictly diagonal Q_diag=diag(Var(resid)), solved via Smith doubling.",
            "mou_ec_diag_q": "Standard diagonal-Sigma_in continuous-time MOU-EC (Gilson et al. 2016, 2020): Hurwitz J_0 + strictly diagonal Sigma_in, solved via Cayley-Smith doubling.",
            "mindy": "Continuous-time nonlinear neural twin (Singh et al. 2020, NeuroImage): dx/dt = W psi_alpha(x) - D x with sparse+low-rank W, positive D, max Re(J_lin)<0, evaluated via matched-noise stochastic Euler-Maruyama (T=4000, 200 burn-in).",
            "two_timescale_cayley_smith_mou": "Ours: Continuous-time Hurwitz MOU generator J_0 + full-PSD Lyapunov input covariance Sigma_in_0 solved via Cayley-Smith doubling (exact V4-E2 adapter).",
        },
        "n_arms": len(arm_specs), "gate_thresholds": {"min_heldout_fc0_r": 0.85, "max_homotopic_mae": 0.08},
        "mindy_config": {"b": MINDY_B, "rollout_steps_at_tr": MINDY_ROLLOUT_STEPS, "burnin_steps_at_tr": MINDY_ROLLOUT_BURNIN, "rollout_seed": MINDY_ROLLOUT_SEED},
        "summary_25_arms": summary_25_arms,
        "subject_identifiability": {"total_subjects_across_3_cohorts": int(np.sum(weights)), "summary_across_cohorts": fp_summary, "cohorts": fp_cohorts_report},
        "reference_reproducibility_check": {
            "n_arms_verified": len(ref_reports), "max_abs_diff_fc0_r": round(max_fc0_d, 6),
            "max_abs_diff_homotopic_mae": round(max_mae_d, 6), "max_abs_diff_fc_lag_r": round(max_lag_d, 6),
            "all_25_arms_exact_match": bool(all_ref_match and len(ref_reports) == 25),
        },
        "per_arm": per_arm, "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Suite A] Saved -> {out} ({report['elapsed_sec']}s) | Ours={summary_25_arms['two_timescale_cayley_smith_mou']['pass_rate_str']}", flush=True)
    return report


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ap = argparse.ArgumentParser(description="Phase 4.1 Suite A: 25-Arm VBT Baseline Benchmark.")
    ap.add_argument("--output", default="results/benchmarks/suite_a_vbt_baselines.json")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    run_suite_a_benchmark(output_path=args.output, max_workers=args.workers)
