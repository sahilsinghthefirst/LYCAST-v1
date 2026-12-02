from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import logm

from brain_rewire.data.atlas import (
    fetch_mica_mics_group_c0,
    get_msc_false_alarm_subjects,
    validate_msc_false_alarm_cohort,
)
from brain_rewire.lyapunov.mou_cayley_smith import (
    max_real_eigenvalue,
    mou_sample_at_tr,
    solve_continuous_lyapunov_cayley_smith_numpy,
)


@dataclass
class MOUBaseline:

    d0: np.ndarray
    W0: np.ndarray
    Sigma_in0: np.ndarray
    theta: np.ndarray
    tr_sec: float
    C0: np.ndarray | None = None
    person_vector: np.ndarray | None = None
    _L0_diag: np.ndarray | None = None
    _L0_off: np.ndarray | None = None
    _theta_ref_by_solver: dict[tuple[int, float], np.ndarray] | None = None

    def get_subtr_sqrt_factors(self) -> tuple[np.ndarray, np.ndarray]:
        if self._L0_diag is None or self._L0_off is None:
            q_sym = 0.5 * (self.Sigma_in0 + self.Sigma_in0.T)
            ev, V = np.linalg.eigh(q_sym)
            L0 = (V * np.sqrt(np.maximum(ev, 0.0))[None, :]) @ V.T
            L0 = 0.5 * (L0 + L0.T)
            self._L0_diag = np.diag(L0).copy()
            L0_off = L0.copy()
            np.fill_diagonal(L0_off, 0.0)
            self._L0_off = L0_off
        return self._L0_diag, self._L0_off

    @property
    def J0(self) -> np.ndarray:
        return -np.diag(self.d0) + self.W0

    @property
    def n_rois(self) -> int:
        return int(self.d0.shape[0])

    @classmethod
    def from_generator(
        cls,
        J0: np.ndarray,
        Sigma_in0: np.ndarray,
        tr_sec: float,
        C0: np.ndarray | None = None,
        person_vector: np.ndarray | None = None,
        hurwitz_margin: float = 0.05,
    ) -> MOUBaseline:
        J = np.array(J0, dtype=np.float64, copy=True)
        Q = np.array(Sigma_in0, dtype=np.float64, copy=True)
        Q = 0.5 * (Q + Q.T)
        d0 = np.maximum(-np.diag(J), hurwitz_margin)
        W0 = J.copy()
        np.fill_diagonal(W0, 0.0)
        J_clean = -np.diag(d0) + W0
        absc = max_real_eigenvalue(J_clean)
        if absc >= -hurwitz_margin:
            shift = absc + hurwitz_margin + 1.0e-3
            d0 = d0 + shift
            J_clean = -np.diag(d0) + W0

        Sigma0 = solve_continuous_lyapunov_cayley_smith_numpy(
            J_clean, Q, max_iters=24, tol=1.0e-13, check_stability=True
        )
        theta = np.maximum(np.diag(Sigma0), 1.0e-12)
        return cls(
            d0=d0,
            W0=W0,
            Sigma_in0=Q,
            theta=theta,
            tr_sec=float(tr_sec),
            C0=None if C0 is None else np.asarray(C0, dtype=np.float64),
            person_vector=None if person_vector is None else np.asarray(person_vector, dtype=np.float64),
        )


@dataclass
class MOUAdapterFitReport:
    subject: str
    cohort: str
    tr_sec: float
    n_rois: int
    n_fit_frames: int
    n_test_frames: int
    heldout_whole_brain_fc0_r: float
    heldout_homotopic_mean_abs_err: float
    heldout_homotopic_signed_err: float
    heldout_primary_edge_emp: float
    heldout_primary_edge_mod: float
    heldout_primary_edge_abs_err: float
    heldout_fc_lag_r: float
    max_real_eig_J0: float
    min_eig_Sigma_in0: float
    psd_clip_energy_frac: float
    gate_pass: bool


def load_frozen_mou_baseline(npz_path: str | Path) -> MOUBaseline:
    d = np.load(npz_path, allow_pickle=True)
    return MOUBaseline(
        d0=np.asarray(d["d0"], dtype=np.float64),
        W0=np.asarray(d["W0"], dtype=np.float64),
        Sigma_in0=np.asarray(d["Sigma_in0"], dtype=np.float64),
        theta=np.asarray(d["theta"], dtype=np.float64),
        tr_sec=float(d["tr_sec"]),
    )


def save_frozen_mou_baseline(path: Path, baseline: MOUBaseline, **meta: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        d0=baseline.d0.astype(np.float64),
        W0=baseline.W0.astype(np.float64),
        Sigma_in0=baseline.Sigma_in0.astype(np.float64),
        theta=baseline.theta.astype(np.float64),
        tr_sec=np.float64(baseline.tr_sec),
        **meta,
    )


def _load_standardized_frames(
    npz_paths: list[Path],
    n_rois: int,
    lag_steps: int = 1,
    frame_slice: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    zs, xs, ys = [], [], []
    for p in npz_paths:
        d = np.load(p, allow_pickle=True)
        ts = np.asarray(d["ts"], dtype=np.float64)[:, :n_rois]
        tmask = np.asarray(d["tmask"], dtype=bool)
        if frame_slice is not None:
            t_total = len(tmask)
            s_idx = int(round(frame_slice[0] * t_total))
            e_idx = int(round(frame_slice[1] * t_total))
            ts = ts[s_idx:e_idx]
            tmask = tmask[s_idx:e_idx]
        if int(tmask.sum()) < 20:
            continue
        valid = ts[tmask]
        mu = valid.mean(axis=0, keepdims=True)
        sd = np.maximum(valid.std(axis=0, keepdims=True), 1.0e-6)
        ts_z = (ts - mu) / sd
        zs.append(ts_z[tmask])
        pair_mask = tmask[:-lag_steps] & tmask[lag_steps:]
        if int(pair_mask.sum()) >= 10:
            xs.append(ts_z[:-lag_steps][pair_mask])
            ys.append(ts_z[lag_steps:][pair_mask])
    if not zs or not xs:
        raise ValueError(f"Insufficient valid frames across {len(npz_paths)} sessions.")
    return np.vstack(zs), np.vstack(xs), np.vstack(ys)


def _empirical_cov_and_fc(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zc = Z - Z.mean(axis=0, keepdims=True)
    cov = (zc.T @ zc) / max(len(Z) - 1, 1)
    cov = 0.5 * (cov + cov.T)
    std = np.sqrt(np.maximum(np.diag(cov), 1.0e-12))
    fc = np.clip(cov / np.outer(std, std), -1.0, 1.0)
    np.fill_diagonal(fc, 1.0)
    return cov, 0.5 * (fc + fc.T)


def _empirical_lag_fc(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    xc = X - X.mean(axis=0, keepdims=True)
    yc = Y - Y.mean(axis=0, keepdims=True)
    cov1 = (yc.T @ xc) / max(len(X) - 1, 1)
    sx = np.sqrt(np.maximum(np.var(xc, axis=0), 1.0e-12))
    sy = np.sqrt(np.maximum(np.var(yc, axis=0), 1.0e-12))
    return np.clip(cov1 / np.outer(sy, sx), -1.0, 1.0)


def fit_mou_generator_and_input_cov(
    Z_fit: np.ndarray,
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    tr_sec: float,
    C0: np.ndarray,
    M_prior: np.ndarray | None = None,
    Sigma0_prior: np.ndarray | None = None,
    ridge_alpha: float = 0.30,
    cov_shrink: float = 0.08,
    hurwitz_margin: float = 0.08,
    min_eig_M_real: float = 0.08,
    max_spectral_radius_M: float = 0.94,
) -> tuple[MOUBaseline, np.ndarray, float]:
    n_samples, n = X_fit.shape
    XtX = (X_fit.T @ X_fit) / n_samples
    XtY = (X_fit.T @ Y_fit) / n_samples

    c_max = float(np.max(C0)) if float(np.max(C0)) > 0 else 1.0
    c_rel = C0 / c_max
    pen_mat = 1.0 + 6.0 * np.exp(-4.0 * c_rel)
    np.fill_diagonal(pen_mat, 0.20)

    if M_prior is None:
        M_pr = np.eye(n, dtype=np.float64) * float(np.exp(-0.35 * tr_sec))
    else:
        M_pr = np.asarray(M_prior, dtype=np.float64)

    M = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        diag_pen = ridge_alpha * pen_mat[i]
        lhs = XtX + np.diag(diag_pen)
        rhs = XtY[:, i] + diag_pen * M_pr[i]
        M[i] = np.linalg.solve(lhs, rhs)

    eigs_M = np.linalg.eigvals(M)
    rho = float(np.max(np.abs(eigs_M)))
    if rho >= max_spectral_radius_M:
        M = M * (max_spectral_radius_M / (rho + 1.0e-12))

    min_re = float(np.min(np.real(np.linalg.eigvals(M))))
    if min_re < min_eig_M_real:
        eps_shift = (min_eig_M_real - min_re) / (1.0 - min_re + 1.0e-6)
        eps_shift = min(max(eps_shift, 0.0), 0.35)
        M = (1.0 - eps_shift) * M + eps_shift * np.eye(n, dtype=np.float64)

    J_raw = np.real(logm(M)) / float(tr_sec)
    absc = max_real_eigenvalue(J_raw)
    if absc >= -hurwitz_margin:
        J_raw = J_raw - (absc + hurwitz_margin + 1.0e-3) * np.eye(n, dtype=np.float64)

    Sigma0_emp, _ = _empirical_cov_and_fc(Z_fit)
    if Sigma0_prior is not None:
        Sigma0_reg = (1.0 - cov_shrink) * Sigma0_emp + cov_shrink * Sigma0_prior
    else:
        Sigma0_reg = (1.0 - cov_shrink) * Sigma0_emp + cov_shrink * np.diag(np.diag(Sigma0_emp))
    Sigma0_reg = 0.5 * (Sigma0_reg + Sigma0_reg.T)

    Sigma_in_raw = -(J_raw @ Sigma0_reg + Sigma0_reg @ J_raw.T)
    Sigma_in_raw = 0.5 * (Sigma_in_raw + Sigma_in_raw.T)

    ev, evec = np.linalg.eigh(Sigma_in_raw)
    neg_energy = float(np.sum(np.minimum(ev, 0.0) ** 2))
    tot_energy = float(np.sum(ev**2)) + 1.0e-12
    psd_clip_frac = float(np.sqrt(neg_energy / tot_energy))
    ev_psd = np.maximum(ev, 1.0e-4)
    Sigma_in0 = (evec * ev_psd[None, :]) @ evec.T
    Sigma_in0 = 0.5 * (Sigma_in0 + Sigma_in0.T)

    baseline = MOUBaseline.from_generator(
        J0=J_raw,
        Sigma_in0=Sigma_in0,
        tr_sec=tr_sec,
        C0=C0,
        hurwitz_margin=hurwitz_margin,
    )
    return baseline, M, psd_clip_frac


def evaluate_mou_adapter_heldout(
    subject: str,
    cohort: str,
    baseline: MOUBaseline,
    Z_test: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    n_fit_frames: int,
    primary_edge: tuple[int, int] = (23, 126),
    homotopic_pairs: list[tuple[int, int]] | None = None,
    psd_clip_frac: float = 0.0,
) -> MOUAdapterFitReport:
    rd = mou_sample_at_tr(baseline.J0, baseline.Sigma_in0, tr_sec=baseline.tr_sec, max_iters=20, tol=1.0e-12)
    fc_mod = rd.FC0
    fclag_mod = rd.FC_lag

    _, fc_emp = _empirical_cov_and_fc(Z_test)
    fclag_emp = _empirical_lag_fc(X_test, Y_test)

    n = baseline.n_rois
    iu, ju = np.triu_indices(n, k=1)
    r_wb = float(np.corrcoef(fc_mod[iu, ju], fc_emp[iu, ju])[0, 1])

    mask_off = ~np.eye(n, dtype=bool)
    r_lag = float(np.corrcoef(fclag_mod[mask_off], fclag_emp[mask_off])[0, 1])

    if homotopic_pairs is None:
        n_hemi = n // 2
        homotopic_pairs = [(i, i + n_hemi) for i in range(n_hemi)]
    h_diffs = np.array([fc_mod[i, j] - fc_emp[i, j] for i, j in homotopic_pairs], dtype=np.float64)
    h_mae = float(np.mean(np.abs(h_diffs)))
    h_signed = float(np.mean(h_diffs))

    pi, pj = primary_edge
    pe_emp = float(fc_emp[pi, pj])
    pe_mod = float(fc_mod[pi, pj])
    pe_err = abs(pe_mod - pe_emp)

    absc = max_real_eigenvalue(baseline.J0)
    min_ev_q = float(np.min(np.linalg.eigvalsh(baseline.Sigma_in0)))
    gate_pass = (r_wb >= 0.85) and (h_mae <= 0.08)

    return MOUAdapterFitReport(
        subject=subject,
        cohort=cohort,
        tr_sec=baseline.tr_sec,
        n_rois=n,
        n_fit_frames=n_fit_frames,
        n_test_frames=len(Z_test),
        heldout_whole_brain_fc0_r=round(r_wb, 4),
        heldout_homotopic_mean_abs_err=round(h_mae, 4),
        heldout_homotopic_signed_err=round(h_signed, 4),
        heldout_primary_edge_emp=round(pe_emp, 4),
        heldout_primary_edge_mod=round(pe_mod, 4),
        heldout_primary_edge_abs_err=round(pe_err, 4),
        heldout_fc_lag_r=round(r_lag, 4),
        max_real_eig_J0=round(absc, 4),
        min_eig_Sigma_in0=round(min_ev_q, 6),
        psd_clip_energy_frac=round(psd_clip_frac, 4),
        gate_pass=gate_pass,
    )


def fit_msc_group_mou_prior(
    n_cortical: int = 200,
    msc_cache_root: str | Path = "data/parcellated/ds000224",
    atlas_dir: str | Path = "data/atlases",
) -> dict[str, Any]:
    msc_subs = get_msc_false_alarm_subjects()
    validate_msc_false_alarm_cohort(msc_subs)

    C0_200 = np.asarray(
        fetch_mica_mics_group_c0(scale=n_cortical, cache_dir=atlas_dir)["C0_cortical"],
        dtype=np.float64,
    )
    msc_paths: list[Path] = []
    for sub in msc_subs:
        sdir = Path(msc_cache_root) / sub
        msc_paths.extend(sorted(sdir.glob(f"ses-func*_schaefer{n_cortical}.npz")))
    if not msc_paths:
        raise FileNotFoundError(f"No cached Patch-3 MSC scans found under {msc_cache_root}")

    Z_msc, X_msc, Y_msc = _load_standardized_frames(msc_paths, n_rois=n_cortical, lag_steps=1)
    Sigma0_msc, _ = _empirical_cov_and_fc(Z_msc)
    base_msc, _, clip_frac = fit_mou_generator_and_input_cov(
        Z_msc, X_msc, Y_msc, tr_sec=2.2, C0=C0_200, ridge_alpha=0.45, cov_shrink=0.05
    )
    return {
        "baseline": base_msc,
        "J_group": base_msc.J0,
        "Sigma_in_group": base_msc.Sigma_in0,
        "Sigma0_group": Sigma0_msc,
        "C0_200": C0_200,
        "n_msc_subjects": len(msc_subs),
        "n_msc_sessions": len(msc_paths),
        "psd_clip_frac": clip_frac,
    }
