from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, filtfilt, hilbert

from brain_rewire_v9.baselines import _baseline_from_cov_and_transition, _cov_and_fc, _fit_ridge_transition
from brain_rewire_v9.guards import assert_not_external_cohort
from brain_rewire_v9.lyapunov import mou_sample_at_dt
from brain_rewire_v9.operator import V9Baseline, build_structural_gate_matrix


def compute_eeg_band_envelope(
    raw_ts: np.ndarray,
    sfreq_hz: float,
    band_hz: tuple[float, float] = (8.0, 13.0),
    downsample_to_hz: float = 100.0,
) -> tuple[np.ndarray, float]:
    x = np.asarray(raw_ts, dtype=np.float64)
    nyq = 0.5 * float(sfreq_hz)
    lo = max(band_hz[0] / nyq, 1.0e-4)
    hi = min(band_hz[1] / nyq, 0.99)
    b, a = butter(4, [lo, hi], btype="band")
    xf = filtfilt(b, a, x, axis=0)
    env = np.log(np.maximum(np.abs(hilbert(xf, axis=0)), 1.0e-8))
    step = max(int(round(float(sfreq_hz) / float(downsample_to_hz))), 1)
    env_ds = env[::step]
    dt_sec = float(step) / float(sfreq_hz)
    return env_ds, dt_sec


def fit_eeg_mou_baseline(
    ts: np.ndarray,
    dt_sec: float,
    prior_cov: np.ndarray | None = None,
    prior_M: np.ndarray | None = None,
    spatial_prior: np.ndarray | None = None,
    ridge_alpha: float = 0.20,
) -> tuple[V9Baseline, dict[str, Any]]:
    x = np.asarray(ts, dtype=np.float64)
    mu = x.mean(axis=0, keepdims=True)
    sd = np.maximum(x.std(axis=0, keepdims=True), 1.0e-6)
    z = (x - mu) / sd
    n_t, n_ch = z.shape

    mid = n_t // 2
    triu = np.triu_indices(n_ch, k=1)
    _, fc1 = _cov_and_fc(z[:mid])
    _, fc2 = _cov_and_fc(z[mid:])
    r_half = float(np.corrcoef(fc1[triu], fc2[triu])[0, 1]) if n_t >= 40 else 0.50
    if not np.isfinite(r_half):
        r_half = 0.50
    rho_s = float(np.clip((2.0 * max(r_half, 0.0256)) / (1.0 + max(r_half, 0.0256)), 0.05, 0.98))

    C0 = np.ones((n_ch, n_ch), dtype=np.float64) if spatial_prior is None else np.asarray(spatial_prior, dtype=np.float64)
    np.fill_diagonal(C0, 0.0)
    C_tilde = build_structural_gate_matrix(C0, n_ch, floor_eps=0.10, add_homotopic=False)

    S_hat, fc_hat = _cov_and_fc(z)
    M_hat = _fit_ridge_transition(z[:-1], z[1:], dt_sec, C0, ridge_alpha=ridge_alpha)

    if prior_cov is not None and prior_M is not None:
        S_use = rho_s * S_hat + (1.0 - rho_s) * prior_cov
        M_use = rho_s * M_hat + (1.0 - rho_s) * prior_M
    else:
        S_use, M_use = S_hat, M_hat

    h_margin = max(0.08, 0.005 / max(float(dt_sec), 1.0e-3))
    base, psd_clip = _baseline_from_cov_and_transition(
        S_use, M_use, tr_sec=dt_sec, C_tilde=C_tilde, rho_reliability=rho_s,
        hurwitz_margin=h_margin, max_spectral_radius_M=0.98, min_eig_M_real=0.05, cov_diag_reg=0.02,
    )
    obs_mod = mou_sample_at_dt(base.J0, base.Sigma_in0, dt_sec)
    fc_r = float(np.corrcoef(fc_hat[triu], obs_mod["FC0"][triu])[0, 1])
    return base, {
        "n_channels": n_ch,
        "dt_sec": float(dt_sec),
        "r_half": round(r_half, 4),
        "rho_s": round(rho_s, 4),
        "fc0_fit_r": round(fc_r, 4),
        "psd_clip_energy_frac": round(psd_clip, 6),
        "max_real_eig_J0": round(float(np.max(np.real(np.linalg.eigvals(base.J0)))), 4),
    }


def generate_synthetic_eeg_baseline(
    n_channels: int = 16,
    dt_sec: float = 0.010,
    n_samples: int = 8000,
    seed: int = 202690,
) -> tuple[V9Baseline, np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    d_true = rng.uniform(8.0, 14.0, size=n_channels)
    W_true = rng.normal(0.0, 1.4, size=(n_channels, n_channels))
    np.fill_diagonal(W_true, 0.0)
    J_true = -np.diag(d_true) + W_true
    absc = float(np.max(np.real(np.linalg.eigvals(J_true))))
    if absc >= -2.0:
        J_true -= (absc + 2.5) * np.eye(n_channels)

    F = rng.normal(0.0, 1.0, size=(n_channels, n_channels))
    Q_true = F @ F.T + 2.0 * np.eye(n_channels)
    obs = mou_sample_at_dt(J_true, Q_true, dt_sec)
    M = obs["M_dt"]
    S0 = obs["Sigma0"]
    Q_step = S0 - M @ S0 @ M.T
    Q_step = 0.5 * (Q_step + Q_step.T)
    ev, V = np.linalg.eigh(Q_step)
    L_step = (V * np.sqrt(np.maximum(ev, 1.0e-12))[None, :]) @ V.T

    X = np.zeros((n_samples + 400, n_channels), dtype=np.float64)
    eps = rng.standard_normal((n_samples + 400, n_channels))
    for t in range(1, len(X)):
        X[t] = X[t - 1] @ M.T + eps[t] @ L_step.T
    ts = X[400:]
    base, report = fit_eeg_mou_baseline(ts, dt_sec=dt_sec)
    return base, ts, report


def load_eeg_file_mne(file_path: str | Path, allow_phase2_authorized: bool = False) -> tuple[np.ndarray, float, list[str]]:
    if not allow_phase2_authorized:
        assert_not_external_cohort(file_path)
    try:
        import mne
    except ImportError as exc:
        raise ImportError("Optional `mne` package is required only for Phase II EEG file loading.") from exc
    p = Path(file_path)
    suf = p.suffix.lower()
    if suf == ".set":
        raw = mne.io.read_raw_eeglab(str(p), preload=True, verbose=False)
    elif suf == ".edf":
        raw = mne.io.read_raw_edf(str(p), preload=True, verbose=False)
    elif suf == ".bdf":
        raw = mne.io.read_raw_bdf(str(p), preload=True, verbose=False)
    elif suf == ".vhdr":
        raw = mne.io.read_raw_brainvision(str(p), preload=True, verbose=False)
    else:
        raw = mne.io.read_raw_fif(str(p), preload=True, verbose=False)
    raw.pick_types(eeg=True, exclude="bads")
    data = raw.get_data().T.astype(np.float64)
    return data, float(raw.info["sfreq"]), list(raw.ch_names)
