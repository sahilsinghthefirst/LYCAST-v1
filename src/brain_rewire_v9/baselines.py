from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import logm

from brain_rewire_v9.guards import assert_not_external_cohort
from brain_rewire_v9.lyapunov import max_real_eigenvalue, solve_continuous_lyapunov_cayley_smith
from brain_rewire_v9.operator import V9Baseline, build_structural_gate_matrix


def _zscore_valid_frames(ts: np.ndarray, tmask: np.ndarray, n_rois: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(ts, dtype=np.float64)[:, :n_rois]
    m = np.asarray(tmask, dtype=bool)
    if int(m.sum()) < 20:
        m = np.ones(len(x), dtype=bool)
    valid = x[m]
    mu = valid.mean(axis=0, keepdims=True)
    sd = np.maximum(valid.std(axis=0, keepdims=True), 1.0e-6)
    xz = (x - mu) / sd
    z_all = xz[m]
    pm = m[:-1] & m[1:]
    if int(pm.sum()) < 10:
        return z_all, z_all[:-1], z_all[1:]
    return z_all, xz[:-1][pm], xz[1:][pm]


def _cov_and_fc(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zc = Z - Z.mean(axis=0, keepdims=True)
    cov = (zc.T @ zc) / max(len(Z) - 1, 1)
    cov = 0.5 * (cov + cov.T)
    sd = np.sqrt(np.maximum(np.diag(cov), 1.0e-12))
    fc = np.clip(cov / np.outer(sd, sd), -1.0, 1.0)
    np.fill_diagonal(fc, 1.0)
    return cov, 0.5 * (fc + fc.T)


def _fit_ridge_transition(
    X: np.ndarray,
    Y: np.ndarray,
    tr_sec: float,
    C0: np.ndarray,
    M_prior: np.ndarray | None = None,
    ridge_alpha: float = 0.30,
) -> np.ndarray:
    n_s, n = X.shape
    XtX = (X.T @ X) / max(n_s, 1)
    XtY = (X.T @ Y) / max(n_s, 1)
    c_max = float(np.max(C0)) if float(np.max(C0)) > 0 else 1.0
    pen = 1.0 + 6.0 * np.exp(-4.0 * (C0 / c_max))
    np.fill_diagonal(pen, 0.20)
    M_pr = np.eye(n, dtype=np.float64) * float(np.exp(-0.35 * tr_sec)) if M_prior is None else np.asarray(M_prior, dtype=np.float64)
    M = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        dp = ridge_alpha * pen[i]
        M[i] = np.linalg.solve(XtX + np.diag(dp), XtY[:, i] + dp * M_pr[i])
    return M


def compute_split_half_reliability_and_stats(
    pre_npz_paths: list[Path],
    tr_sec: float,
    C0: np.ndarray,
    n_rois: int = 200,
    ridge_alpha: float = 0.30,
) -> dict[str, Any]:
    zs, xs, ys = [], [], []
    for p in pre_npz_paths:
        assert_not_external_cohort(p)
        d = np.load(p, allow_pickle=True)
        z_i, x_i, y_i = _zscore_valid_frames(d["ts"], d["tmask"], n_rois)
        zs.append(z_i); xs.append(x_i); ys.append(y_i)
    Z_all = np.vstack(zs)
    X_all = np.vstack(xs)
    Y_all = np.vstack(ys)

    mid = len(Z_all) // 2
    triu = np.triu_indices(n_rois, k=1)
    if mid >= 15 and (len(Z_all) - mid) >= 15:
        _, fc1 = _cov_and_fc(Z_all[:mid])
        _, fc2 = _cov_and_fc(Z_all[mid:])
        r_half = float(np.corrcoef(fc1[triu], fc2[triu])[0, 1])
        if not np.isfinite(r_half):
            r_half = 0.30
    else:
        r_half = 0.30

    r_clamped = max(r_half, 0.0256)
    rho_sb = float(np.clip((2.0 * r_clamped) / (1.0 + r_clamped), 0.05, 0.98))
    Sigma0_hat, fc0_hat = _cov_and_fc(Z_all)
    M_hat = _fit_ridge_transition(X_all, Y_all, tr_sec, C0, ridge_alpha=ridge_alpha)
    return {
        "r_half": r_half,
        "rho_s": rho_sb,
        "Sigma0_hat": Sigma0_hat,
        "fc0_hat": fc0_hat,
        "M_hat": M_hat,
        "n_frames": int(len(Z_all)),
    }


def _baseline_from_cov_and_transition(
    Sigma0: np.ndarray,
    M_raw: np.ndarray,
    tr_sec: float,
    C_tilde: np.ndarray,
    theta_M_init: np.ndarray | None = None,
    rho_reliability: float = 0.85,
    hurwitz_margin: float = 0.08,
    min_eig_M_real: float = 0.08,
    max_spectral_radius_M: float = 0.94,
    cov_diag_reg: float = 0.08,
) -> tuple[V9Baseline, float]:
    n = Sigma0.shape[0]
    M = np.array(M_raw, dtype=np.float64, copy=True)

    eigs_M = np.linalg.eigvals(M)
    rho_m = float(np.max(np.abs(eigs_M)))
    if rho_m >= max_spectral_radius_M:
        M = M * (max_spectral_radius_M / (rho_m + 1.0e-12))

    min_re = float(np.min(np.real(np.linalg.eigvals(M))))
    if min_re < min_eig_M_real:
        eps_s = min(max((min_eig_M_real - min_re) / (1.0 - min_re + 1.0e-6), 0.0), 0.35)
        M = (1.0 - eps_s) * M + eps_s * np.eye(n, dtype=np.float64)

    J_raw = np.real(logm(M)) / float(tr_sec)
    absc = max_real_eigenvalue(J_raw)
    if absc >= -hurwitz_margin:
        J_raw = J_raw - (absc + hurwitz_margin + 1.0e-3) * np.eye(n, dtype=np.float64)

    S_sym = 0.5 * (Sigma0 + Sigma0.T)
    S_reg = (1.0 - cov_diag_reg) * S_sym + cov_diag_reg * np.diag(np.diag(S_sym))
    Q_raw = -(J_raw @ S_reg + S_reg @ J_raw.T)
    Q_raw = 0.5 * (Q_raw + Q_raw.T)

    ev, V = np.linalg.eigh(Q_raw)
    neg_e = float(np.sum(np.minimum(ev, 0.0) ** 2))
    tot_e = float(np.sum(ev ** 2)) + 1.0e-12
    psd_clip = float(np.sqrt(neg_e / tot_e))
    ev_pos = np.maximum(ev, 1.0e-4)
    Q_psd = (V * ev_pos[None, :]) @ V.T
    Q_psd = 0.5 * (Q_psd + Q_psd.T)

    d0 = np.maximum(-np.diag(J_raw), hurwitz_margin)
    W0 = J_raw.copy()
    np.fill_diagonal(W0, 0.0)
    J_clean = -np.diag(d0) + W0
    S0_mod = solve_continuous_lyapunov_cayley_smith(J_clean, Q_psd, max_iters=26, tol=1.0e-13)
    th = np.maximum(np.diag(S0_mod), 1.0e-12)
    sd = np.sqrt(th)
    fc0_mod = np.clip(S0_mod / np.outer(sd, sd), -1.0, 1.0)
    np.fill_diagonal(fc0_mod, 1.0)
    base = V9Baseline(
        d0=d0,
        W0=W0,
        Sigma_in0=Q_psd,
        theta=th,
        tr_sec=float(tr_sec),
        C_tilde=C_tilde,
        theta_M_init=theta_M_init,
        rho_reliability=float(rho_reliability),
        fc0_baseline=0.5 * (fc0_mod + fc0_mod.T),
    )
    return base, psd_clip


def fit_eb_baseline_twin(
    Sigma0_hat: np.ndarray,
    M_hat: np.ndarray,
    Sigma0_prior: np.ndarray,
    M_prior: np.ndarray,
    rho_s: float,
    tr_sec: float,
    C_tilde: np.ndarray,
    theta_M_init: np.ndarray | None = None,
    hurwitz_margin: float = 0.08,
) -> tuple[V9Baseline, float]:
    w = float(np.clip(rho_s, 0.05, 0.98))
    S_eb = w * Sigma0_hat + (1.0 - w) * Sigma0_prior
    M_eb = w * M_hat + (1.0 - w) * M_prior
    return _baseline_from_cov_and_transition(
        S_eb, M_eb, tr_sec=tr_sec, C_tilde=C_tilde, theta_M_init=theta_M_init,
        rho_reliability=w, hurwitz_margin=hurwitz_margin,
    )


def compute_or_load_raw_prescan_stats(
    cohort_cache_key: str,
    subject_pre_paths: list[list[Path]],
    tr_sec: float,
    C0: np.ndarray,
    cache_dir: Path | None = Path("results/v9_dev/_eb_cache"),
) -> dict[str, np.ndarray]:
    for ps in subject_pre_paths:
        for p in ps:
            assert_not_external_cohort(p)
    n_subj = len(subject_pre_paths)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cpath = cache_dir / f"{cohort_cache_key}_n{n_subj}_prescan.npz"
        if cpath.exists():
            d = np.load(cpath, allow_pickle=False)
            if int(d["Sigma0_hat"].shape[0]) == n_subj:
                return {
                    "Sigma0_hat": np.asarray(d["Sigma0_hat"], dtype=np.float64),
                    "M_hat": np.asarray(d["M_hat"], dtype=np.float64),
                    "fc0_hat": np.asarray(d["fc0_hat"], dtype=np.float64),
                    "rhos": np.asarray(d["rhos"], dtype=np.float64),
                    "r_halfs": np.asarray(d["r_halfs"], dtype=np.float64),
                }
    raw_stats = [compute_split_half_reliability_and_stats(ps, tr_sec, C0) for ps in subject_pre_paths]
    out = {
        "Sigma0_hat": np.stack([r["Sigma0_hat"] for r in raw_stats], axis=0),
        "M_hat": np.stack([r["M_hat"] for r in raw_stats], axis=0),
        "fc0_hat": np.stack([r["fc0_hat"] for r in raw_stats], axis=0),
        "rhos": np.array([r["rho_s"] for r in raw_stats], dtype=np.float64),
        "r_halfs": np.array([r["r_half"] for r in raw_stats], dtype=np.float64),
    }
    if cache_dir is not None:
        np.savez_compressed(cache_dir / f"{cohort_cache_key}_n{n_subj}_prescan.npz", **out)
    return out


def fit_group_eb_cohort_twins(
    subject_pre_paths: list[list[Path]],
    tr_sec: float,
    C0: np.ndarray,
    C_tilde: np.ndarray,
    normative: NormativeReference | None = None,
    c_norm: float = 0.0,
    cohort_cache_key: str | None = None,
    cache_dir: Path | None = Path("results/v9_dev/_eb_cache"),
    eb_shrinkage_power: float = 1.0,
    spectral_parity: bool = False,
) -> dict[str, Any]:
    if cohort_cache_key is not None:
        raw = compute_or_load_raw_prescan_stats(cohort_cache_key, subject_pre_paths, tr_sec, C0, cache_dir=cache_dir)
        S_all, M_all, fc_all, rhos, r_halfs = raw["Sigma0_hat"], raw["M_hat"], raw["fc0_hat"], raw["rhos"], raw["r_halfs"]
    else:
        raw_stats = [compute_split_half_reliability_and_stats(ps, tr_sec, C0) for ps in subject_pre_paths]
        S_all = np.stack([r["Sigma0_hat"] for r in raw_stats], axis=0)
        M_all = np.stack([r["M_hat"] for r in raw_stats], axis=0)
        fc_all = np.stack([r["fc0_hat"] for r in raw_stats], axis=0)
        rhos = np.array([r["rho_s"] for r in raw_stats], dtype=np.float64)
        r_halfs = np.array([r["r_half"] for r in raw_stats], dtype=np.float64)

    Sigma_bar = np.mean(S_all, axis=0)
    M_bar = np.mean(M_all, axis=0)
    fc_bar = np.mean(fc_all, axis=0)

    th_grp = compute_normative_theta_m_init(fc_bar, normative, c_norm) if normative is not None else np.ones(200)
    grp_base, grp_clip = _baseline_from_cov_and_transition(
        Sigma_bar, M_bar, tr_sec=tr_sec, C_tilde=C_tilde, theta_M_init=th_grp, rho_reliability=float(np.mean(rhos))
    )
    hm_subj = max(0.08, float(-max_real_eigenvalue(grp_base.J0))) if spectral_parity else 0.08

    eb_twins: list[V9Baseline] = []
    max_clip = grp_clip
    for s in range(len(rhos)):
        th_s = compute_normative_theta_m_init(fc_all[s], normative, c_norm) if normative is not None else np.ones(200)
        w_eff = float(np.clip(rhos[s] ** float(eb_shrinkage_power), 0.05, 0.98))
        b_s, cl_s = fit_eb_baseline_twin(
            S_all[s], M_all[s], Sigma_bar, M_bar, w_eff, tr_sec, C_tilde,
            theta_M_init=th_s, hurwitz_margin=hm_subj,
        )
        eb_twins.append(b_s)
        max_clip = max(max_clip, cl_s)

    return {
        "group_baseline": grp_base,
        "subject_eb_twins": eb_twins,
        "subject_rhos": rhos,
        "subject_r_halfs": r_halfs,
        "subject_fc0_pre": fc_all,
        "max_psd_clip": float(max_clip),
    }


@dataclass
class NormativeReference:

    fc0_norm_mean: np.ndarray
    nodal_strength_mean: np.ndarray
    nodal_strength_std: np.ndarray
    n_healthy_subjects: int
    gamma_rtm: float = 0.0


def compute_nodal_strength(fc0: np.ndarray) -> np.ndarray:
    m = np.asarray(fc0, dtype=np.float64).copy()
    np.fill_diagonal(m, 0.0)
    return np.sum(m, axis=1) / max(m.shape[0] - 1, 1)


def build_healthy_normative_reference(healthy_pre_fc0_list: list[np.ndarray]) -> NormativeReference:
    arr = np.stack(healthy_pre_fc0_list, axis=0)
    fc_mean = np.mean(arr, axis=0)
    np.fill_diagonal(fc_mean, 1.0)
    strengths = np.stack([compute_nodal_strength(f) for f in healthy_pre_fc0_list], axis=0)
    mu = np.mean(strengths, axis=0)
    sd = np.maximum(np.std(strengths, axis=0, ddof=1), 1.0e-4)
    return NormativeReference(
        fc0_norm_mean=0.5 * (fc_mean + fc_mean.T),
        nodal_strength_mean=mu,
        nodal_strength_std=sd,
        n_healthy_subjects=len(healthy_pre_fc0_list),
        gamma_rtm=0.0,
    )


def compute_normative_theta_m_init(
    fc0_pre: np.ndarray, normative: NormativeReference | None, c_norm: float
) -> np.ndarray:
    n = fc0_pre.shape[0]
    if normative is None or float(c_norm) <= 0.0:
        return np.ones(n, dtype=np.float64)
    s_i = compute_nodal_strength(fc0_pre)
    z_dev = np.clip((s_i - normative.nodal_strength_mean) / normative.nodal_strength_std, -3.0, 3.0)
    return np.exp(float(c_norm) * z_dev)


def predict_rtm_delta_fc0(
    fc0_pre: np.ndarray,
    rho_s: float,
    fc0_norm: np.ndarray,
    gamma_rtm: float,
) -> np.ndarray:
    w_rtm = float(np.clip(float(gamma_rtm) * (1.0 - float(rho_s)), 0.0, 0.95))
    dfc = -w_rtm * (np.asarray(fc0_pre, dtype=np.float64) - np.asarray(fc0_norm, dtype=np.float64))
    np.fill_diagonal(dfc, 0.0)
    return 0.5 * (dfc + dfc.T)


def compute_cohort_rtm_reference_per_subject(
    subject_fc0_pre: np.ndarray,
    fc0_norm: np.ndarray,
    rtm_target: str = "loo_cohort",
) -> np.ndarray:
    n_s = int(subject_fc0_pre.shape[0])
    if rtm_target == "normative" or n_s < 2:
        return np.broadcast_to(fc0_norm[None, :, :], subject_fc0_pre.shape).copy()
    if rtm_target == "loo_cohort":
        tot = np.sum(subject_fc0_pre, axis=0, keepdims=True)
        return (tot - subject_fc0_pre) / float(n_s - 1)
    raise ValueError(f"Unknown rtm_target '{rtm_target}'")


def calibrate_rtm_gamma_on_controls(
    control_records: list[tuple[np.ndarray, np.ndarray, float, np.ndarray]],
) -> dict[str, float]:
    n_rois = control_records[0][0].shape[0]
    triu = np.triu_indices(n_rois, k=1)
    num = 0.0
    den = 0.0
    mse_raw = 0.0
    for fc_pre, fc_post, rho_s, fc_ref in control_records:
        y = fc_post[triu] - fc_pre[triu]
        x = -(1.0 - float(rho_s)) * (fc_pre[triu] - fc_ref[triu])
        num += float(np.dot(x, y))
        den += float(np.dot(x, x))
        mse_raw += float(np.dot(y, y))
    gamma = float(np.clip(num / max(den, 1.0e-12), 0.0, 2.5))
    mse_rtm = 0.0
    for fc_pre, fc_post, rho_s, fc_ref in control_records:
        y = fc_post[triu] - fc_pre[triu]
        x = -(1.0 - float(rho_s)) * (fc_pre[triu] - fc_ref[triu])
        r = y - gamma * x
        mse_rtm += float(np.dot(r, r))
    gain_pct = 100.0 * (mse_raw - mse_rtm) / max(mse_raw, 1.0e-12)
    return {
        "gamma_rtm": round(gamma, 6),
        "n_control_pairs": len(control_records),
        "control_rtm_mse_pct_gain": round(gain_pct, 3),
    }
