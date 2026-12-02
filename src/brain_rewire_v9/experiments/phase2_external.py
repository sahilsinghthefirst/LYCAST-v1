from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter
from scipy.optimize import minimize
from scipy.signal import butter, filtfilt
from scipy.stats import spearmanr, ttest_rel, wilcoxon

from brain_rewire.data.atlas import (
    Nifti1Volume,
    VolumetricSchaefer200Atlas,
    _spread_from_mni,
    fetch_mica_mics_group_c0,
    load_nifti1_file,
)
from brain_rewire_v9.baselines import (
    NormativeReference,
    _baseline_from_cov_and_transition,
    _cov_and_fc,
    _fit_ridge_transition,
    _zscore_valid_frames,
    compute_cohort_rtm_reference_per_subject,
    compute_normative_theta_m_init,
    fit_eb_baseline_twin,
    predict_rtm_delta_fc0,
)
from brain_rewire_v9.eeg_adapter import (
    compute_eeg_band_envelope,
    fit_eeg_mou_baseline,
    load_eeg_file_mne,
)
from brain_rewire_v9.guards import assert_phase2_authorized
from brain_rewire_v9.inversion import circuit_edge_masks, compute_chen_chen_ebic
from brain_rewire_v9.lyapunov import max_real_eigenvalue, mou_sample_at_dt
from brain_rewire_v9.operator import (
    V9Baseline,
    V9OperatorConfig,
    V9Parameters,
    V9SegmentSpec,
    V9TwoStageSTCOperator,
    build_structural_gate_matrix,
    compute_linear_response_u_ext,
    drive_to_u_ext,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


PHASE2_PROTOCOLS: dict[str, dict[str, Any]] = {
    "ds008174": {
        "doi": "10.18112/openneuro.ds008174.v1.0.0",
        "name": "Double-blind cTBS vs. Sham RCT in Cervical Dystonia (resting fMRI)",
        "modality": "fMRI",
        "multiecho": False,
        "polarity": -1.0,
        "kappa_0": 0.50,
        "schedule": "daily_pulsed",
        "duration_days": 14.0,
        "pulse_hours": 1.0 / 60.0,
        "is_focal_neuromod": True,
        "use_normative_clinical_setpoint": True,
        "default_target_mni": [[-32.0, -18.0, 60.0], [32.0, -18.0, 60.0]],
        "target_radius_mm": 20.0,
    },
    "ds003823": {
        "doi": "10.18112/openneuro.ds003823.v1.3.5",
        "name": "5-Week Daily HRV Biofeedback Multi-Echo Resting fMRI RCT (n=177)",
        "modality": "fMRI",
        "multiecho": True,
        "polarity": +1.0,
        "kappa_0": 0.50,
        "schedule": "daily_pulsed",
        "duration_days": 35.0,
        "pulse_hours": 0.5,
        "is_focal_neuromod": False,
        "use_normative_clinical_setpoint": False,
        "default_echo_times_sec": [0.015, 0.034, 0.053],
        "autonomic_circuit": "Schaefer200_SalVentAttn_FrOperIns_Med_plus_Default_mPFC",
    },
    "ds009133": {
        "doi": "10.18112/openneuro.ds009133.v2.0.0",
        "name": "Double-Blind Active 2.0mA / Minimal 0.3mA / Sham 0.0mA tDCS Resting + TMS-EEG RCT (n=42)",
        "modality": "EEG",
        "band_hz": [8.0, 13.0],
        "downsample_hz": 100.0,
        "polarity": +1.0,
        "kappa_0_reference_2p0mA": 0.50,
        "dose_reference_mA": 2.0,
        "dose_arms_mA": {
            "active_2p0mA": 2.0,
            "minimal_0p3mA": 0.3,
            "sham_0p0mA": 0.0,
        },
        "schedule": "acute_rest",
        "pulse_hours": 20.0 / 60.0,
        "post_rest_hours": 10.0 / 60.0,
        "is_focal_neuromod": True,
        "supported_extensions": [".set", ".vhdr", ".edf", ".bdf"],
    },
}


def linear_tdcs_dose_kappa(dose_mA: float, kappa_0_ref: float = 0.50, ref_mA: float = 2.0) -> float:
    return float(max(dose_mA, 0.0) / max(ref_mA, 1.0e-12) * float(kappa_0_ref))


def get_ds008174_target_parcels(
    atlas: VolumetricSchaefer200Atlas | None = None,
    custom_mni_coords: list[tuple[float, float, float]] | None = None,
    n_rois_fallback: int = 200,
) -> list[int]:
    if atlas is None:
        return list(range(min(4, n_rois_fallback)))
    coords = custom_mni_coords or [tuple(c) for c in PHASE2_PROTOCOLS["ds008174"]["default_target_mni"]]
    radius = float(PHASE2_PROTOCOLS["ds008174"]["target_radius_mm"])
    parcels: set[int] = set()
    for xyz in coords:
        _, _, _, sp = _spread_from_mni(atlas, xyz, radius)
        parcels.update(sp)
    return sorted(parcels)


def get_ds003823_autonomic_circuit_parcels(
    atlas: VolumetricSchaefer200Atlas | None = None,
    n_rois_fallback: int = 200,
) -> list[int]:
    if atlas is None:
        return list(range(min(4, n_rois_fallback)))
    nodes: set[int] = set()
    for idx, name in enumerate(atlas.parcel_names):
        if "SalVentAttn" in name and ("FrOperIns" in name or "_Med_" in name):
            nodes.add(idx)
        elif "Default_PFC" in name:
            x, y, _ = atlas.centroids_mni[idx]
            if abs(float(x)) <= 16.0 and float(y) >= 25.0:
                nodes.add(idx)
    return sorted(nodes) if nodes else list(range(min(4, atlas.n_parcels)))


def combine_multiecho_t2star_optimal(
    echo_volumes: list[np.ndarray],
    echo_times_sec: list[float],
    t2star_min_sec: float = 0.010,
    t2star_max_sec: float = 0.120,
) -> tuple[np.ndarray, np.ndarray]:
    if len(echo_volumes) != len(echo_times_sec) or len(echo_volumes) == 0:
        raise ValueError("echo_volumes and echo_times_sec must have matching non-zero length.")
    if len(echo_volumes) == 1:
        vol0 = np.asarray(echo_volumes[0], dtype=np.float32)
        return vol0, np.full(vol0.shape[:3], 0.045, dtype=np.float32)

    tes = np.asarray(echo_times_sec, dtype=np.float64)
    means = np.stack([np.maximum(np.mean(np.asarray(v, dtype=np.float64), axis=-1), 1.0e-3) for v in echo_volumes], axis=0)
    log_m = np.log(means)
    te_c = tes - np.mean(tes)
    denom = float(np.sum(te_c * te_c))
    if denom <= 1.0e-12:
        t2s = np.full(means.shape[1:], 0.045, dtype=np.float64)
    else:
        slope = np.sum(te_c[:, None, None, None] * (log_m - np.mean(log_m, axis=0, keepdims=True)), axis=0) / denom
        r2s = np.clip(-slope, 1.0 / t2star_max_sec, 1.0 / t2star_min_sec)
        t2s = 1.0 / r2s

    w_raw = tes[:, None, None, None] * np.exp(-tes[:, None, None, None] / t2s[None, :, :, :])
    w_norm = w_raw / np.maximum(np.sum(w_raw, axis=0, keepdims=True), 1.0e-12)

    combined = np.zeros_like(np.asarray(echo_volumes[0], dtype=np.float64))
    for e_idx, vol in enumerate(echo_volumes):
        combined += w_norm[e_idx][..., None] * np.asarray(vol, dtype=np.float64)
    return combined.astype(np.float32), t2s.astype(np.float32)


def _n4_lite_bias_flatten(vol_3d: np.ndarray, sigma_vox: float = 4.0) -> np.ndarray:
    v = np.maximum(np.asarray(vol_3d, dtype=np.float64), 0.0)
    pos = v[v > np.percentile(v, 25.0)]
    if pos.size == 0:
        return v
    med = float(np.median(pos))
    smooth = gaussian_filter(v, sigma=sigma_vox)
    floor = max(0.15 * med, 1.0e-6)
    return v / np.maximum(smooth, floor) * med


def _deterministic_rigid_or_affine_align(
    moving_3d: np.ndarray,
    fixed_3d: np.ndarray,
    dof: int = 6,
) -> np.ndarray:
    m_flat = _n4_lite_bias_flatten(moving_3d)
    f_flat = _n4_lite_bias_flatten(fixed_3d)
    f_norm = f_flat - float(np.mean(f_flat))
    f_denom = float(np.linalg.norm(f_norm)) + 1.0e-12
    center = 0.5 * (np.asarray(fixed_3d.shape, dtype=np.float64) - 1.0)

    def _params_to_mat(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tx, ty, tz, rx, ry, rz = p[:6]
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        R = (
            np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
            @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
        )
        if dof >= 12 and len(p) >= 12:
            S = np.array(
                [[math.exp(p[6]), p[9], p[10]], [0.0, math.exp(p[7]), p[11]], [0.0, 0.0, math.exp(p[8])]],
                dtype=np.float64,
            )
            A = R @ S
        else:
            A = R
        offset = center - A @ center + np.array([tx, ty, tz], dtype=np.float64)
        return A, offset

    if m_flat.shape == f_flat.shape:
        m0 = m_flat - float(np.mean(m_flat))
        ncc0 = float(np.dot(m0.ravel(), f_norm.ravel()) / ((float(np.linalg.norm(m0)) + 1.0e-12) * f_denom))
        if ncc0 >= 0.96:
            return np.eye(4, dtype=np.float64)

    p0 = np.zeros(12 if dof >= 12 else 6, dtype=np.float64)
    bounds = [(-6.0, 6.0)] * 3 + [(-0.20, 0.20)] * 3
    if dof >= 12:
        bounds += [(-0.15, 0.15)] * 3 + [(-0.10, 0.10)] * 3

    def _loss(p: np.ndarray) -> float:
        A, off = _params_to_mat(p)
        warped = affine_transform(m_flat, A, offset=off, output_shape=f_flat.shape, order=1, mode="constant", cval=0.0)
        w = warped - float(np.mean(warped))
        ncc = float(np.dot(w.ravel(), f_norm.ravel()) / ((float(np.linalg.norm(w)) + 1.0e-12) * f_denom))
        return -ncc

    res = minimize(_loss, p0, method="Powell", bounds=bounds, options={"maxiter": 2, "ftol": 1e-2, "xtol": 1e-2})
    A_opt, off_opt = _params_to_mat(res.x)
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = A_opt
    M[:3, 3] = off_opt
    return M


def extract_and_clean_parcel_timeseries(
    vol: Nifti1Volume,
    atlas_labels_3d: np.ndarray,
    atlas_affine: np.ndarray,
    n_rois: int,
    tr_sec: float | None = None,
    is_mni_space: bool = True,
    mni_template_3d: np.ndarray | None = None,
    ref_native_3d: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    data4d = np.asarray(vol.data, dtype=np.float64)
    if data4d.ndim != 4:
        raise ValueError(f"Expected 4D BOLD volume, got shape {data4d.shape}")
    n_t = int(data4d.shape[3])
    tr = float(tr_sec if (tr_sec is not None and tr_sec > 0) else (vol.tr_sec if vol.tr_sec > 0 else 2.0))

    extra_vox_xform = np.eye(4, dtype=np.float64)
    if not is_mni_space:
        mean_3d = np.mean(data4d, axis=-1)
        if ref_native_3d is not None and ref_native_3d.shape == mean_3d.shape:
            extra_vox_xform = _deterministic_rigid_or_affine_align(mean_3d, ref_native_3d, dof=6)
        elif mni_template_3d is not None and mni_template_3d.shape == mean_3d.shape:
            extra_vox_xform = _deterministic_rigid_or_affine_align(mean_3d, mni_template_3d, dof=12)

    inv_bold_aff = np.linalg.inv(vol.affine)
    atlas_to_bold = extra_vox_xform @ inv_bold_aff @ atlas_affine
    sx, sy, sz = data4d.shape[:3]

    ts = np.zeros((n_t, n_rois), dtype=np.float64)
    empty_parcels = 0
    for pid in range(1, n_rois + 1):
        ijk_a = np.argwhere(atlas_labels_3d == pid)
        if len(ijk_a) == 0:
            empty_parcels += 1
            continue
        ijk_b = np.rint((ijk_a @ atlas_to_bold[:3, :3].T) + atlas_to_bold[:3, 3][None, :]).astype(int)
        inb = (
            (ijk_b[:, 0] >= 0) & (ijk_b[:, 0] < sx)
            & (ijk_b[:, 1] >= 0) & (ijk_b[:, 1] < sy)
            & (ijk_b[:, 2] >= 0) & (ijk_b[:, 2] < sz)
        )
        ijk_v = ijk_b[inb]
        if len(ijk_v) == 0:
            empty_parcels += 1
            continue
        vox_ts = data4d[ijk_v[:, 0], ijk_v[:, 1], ijk_v[:, 2], :]
        ts[:, pid - 1] = np.mean(vox_ts, axis=0)

    drop_init = 4 if n_t >= 60 else 0
    tmask = np.ones(n_t, dtype=bool)
    if drop_init > 0:
        tmask[:drop_init] = False

    t_grid = np.linspace(-1.0, 1.0, n_t, dtype=np.float64)
    X_poly = np.column_stack([np.ones(n_t), t_grid, t_grid * t_grid])
    coef, _, _, _ = np.linalg.lstsq(X_poly, ts, rcond=None)
    ts_det = ts - X_poly @ coef

    nyq = 0.5 / tr
    lo = 0.01 / nyq
    hi = min(0.10 / nyq, 0.95)
    if n_t >= 32 and 0.0 < lo < hi < 1.0:
        b_flt, a_flt = butter(4, [lo, hi], btype="band")
        ts_clean = filtfilt(b_flt, a_flt, ts_det, axis=0)
    else:
        ts_clean = ts_det

    if n_t >= 10:
        dvars = np.sqrt(np.mean(np.diff(ts_clean, axis=0) ** 2, axis=1))
        med = float(np.median(dvars))
        mad = float(np.median(np.abs(dvars - med))) * 1.4826
        if mad > 1.0e-12:
            z_dv = (dvars - med) / mad
            bad_idx = np.flatnonzero(z_dv > 3.5) + 1
            tmask[bad_idx] = False
        if int(tmask.sum()) < max(20, int(0.35 * n_t)):
            tmask[:] = True
            if drop_init > 0:
                tmask[:drop_init] = False

    return ts_clean, tmask, {
        "tr_sec": tr,
        "n_frames_total": n_t,
        "n_frames_kept": int(tmask.sum()),
        "empty_parcels": empty_parcels,
    }


def _read_participants_arms(cohort_dir: Path) -> dict[str, str]:
    tsv = cohort_dir / "participants.tsv"
    if not tsv.exists():
        return {}
    out: dict[str, str] = {}
    with tsv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            sid = (row.get("participant_id") or "").strip()
            if not sid:
                continue
            for col in ("arm", "group", "condition", "intervention", "dose_arm"):
                val = (row.get(col) or "").strip()
                if val:
                    out[sid] = val.lower()
                    break
    return out


def _normalize_arm_label(raw_arm: str, cohort_id: str) -> str:
    s = raw_arm.strip().lower()
    if cohort_id == "ds009133":
        if "2.0" in s or "2p0" in s or "2ma" in s or ("active" in s and "0.3" not in s and "0p3" not in s):
            return "active_2p0mA"
        if "0.3" in s or "0p3" in s or "minimal" in s or "low" in s:
            return "minimal_0p3mA"
        if "sham" in s or "0.0" in s or "0p0" in s or re.search(r"(?:^|[^0-9p.])0\s*ma", s):
            return "sham_0p0mA"
        return "active_2p0mA"
    if "sham" in s or "control" in s or "ctrl" in s or "osc-" in s or "oscillate-" in s or "decrease" in s:
        return "sham" if cohort_id == "ds008174" else "control"
    return "active"


def _read_json_sidecar(data_file: Path) -> dict[str, Any]:
    name = data_file.name
    for ext in (".nii.gz", ".nii", ".vhdr", ".set", ".edf", ".bdf"):
        if name.endswith(ext):
            jpath = data_file.with_name(name[: -len(ext)] + ".json")
            if jpath.exists():
                return json.loads(jpath.read_text(encoding="utf-8"))
    return {}


def _is_pre_session_name(ses_name: str) -> bool:
    s = ses_name.lower()
    return any(tok in s for tok in ("pre", "ses-0", "ses-01", "ses-1", "baseline", "t0", "d0"))


def _is_post_session_name(ses_name: str) -> bool:
    s = ses_name.lower()
    return any(tok in s for tok in ("post", "ses-02", "ses-2", "follow", "t1", "d1", "after", "end"))


def _load_single_or_multiecho_fmri_session(
    func_dir: Path,
    multiecho: bool,
    atlas_labels_3d: np.ndarray,
    atlas_affine: np.ndarray,
    n_rois: int,
    default_tes: list[float],
    ref_native_3d: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray | None]:
    npz_files = sorted(func_dir.glob("*schaefer200.npz")) + sorted(func_dir.glob("*parcellated.npz"))
    if npz_files:
        d = np.load(npz_files[0], allow_pickle=True)
        ts = np.asarray(d["ts"], dtype=np.float64)[:, :n_rois]
        tmask = np.asarray(d["tmask"], dtype=bool) if "tmask" in d else np.ones(len(ts), dtype=bool)
        tr = float(d["tr_sec"]) if "tr_sec" in d else 2.0
        return ts, tmask, tr, ref_native_3d

    nii_files = sorted(func_dir.glob("*bold.nii.gz")) + sorted(func_dir.glob("*bold.nii"))
    if not nii_files:
        raise FileNotFoundError(f"No BOLD `.nii.gz` or `.npz` files found in {func_dir}")

    optcom = [p for p in nii_files if "space-mni152" in p.name.lower() and "optcom" in p.name.lower()]
    mni_preproc = [p for p in nii_files if "space-mni152" in p.name.lower() and "echo-" not in p.name.lower()]
    if optcom:
        chosen = optcom[0]
        vol = load_nifti1_file(chosen)
        side = _read_json_sidecar(chosen)
        tr = float(side.get("RepetitionTime", vol.tr_sec or 2.0))
        ts, tmask, _ = extract_and_clean_parcel_timeseries(vol, atlas_labels_3d, atlas_affine, n_rois, tr_sec=tr, is_mni_space=True)
        return ts, tmask, tr, None

    if multiecho:
        echo_files = sorted([p for p in nii_files if re.search(r"echo-\d+", p.name.lower())])
        if len(echo_files) >= 2:
            vols = [load_nifti1_file(p) for p in echo_files]
            tes = []
            tr = 0.0
            for idx_e, p in enumerate(echo_files):
                side = _read_json_sidecar(p)
                te_val = side.get("EchoTime", default_tes[min(idx_e, len(default_tes) - 1)])
                tes.append(float(te_val))
                if tr <= 0.0 and "RepetitionTime" in side:
                    tr = float(side["RepetitionTime"])
            comb_4d, _ = combine_multiecho_t2star_optimal([v.data for v in vols], tes)
            is_mni = any("space-mni152" in p.name.lower() for p in echo_files)
            tr_use = tr if tr > 0.0 else (vols[0].tr_sec or 2.0)
            comb_vol = Nifti1Volume(data=comb_4d, affine=vols[0].affine, pixdim=vols[0].pixdim, tr_sec=tr_use)
            mean_3d = np.mean(comb_4d, axis=-1) if not is_mni else None
            ts, tmask, _ = extract_and_clean_parcel_timeseries(
                comb_vol, atlas_labels_3d, atlas_affine, n_rois, tr_sec=tr_use, is_mni_space=is_mni, ref_native_3d=ref_native_3d
            )
            return ts, tmask, tr_use, mean_3d

    chosen = mni_preproc[0] if mni_preproc else nii_files[0]
    is_mni = "space-mni152" in chosen.name.lower()
    vol = load_nifti1_file(chosen)
    side = _read_json_sidecar(chosen)
    tr = float(side.get("RepetitionTime", vol.tr_sec or 2.0))
    mean_3d = np.mean(vol.data, axis=-1) if not is_mni else None
    ts, tmask, _ = extract_and_clean_parcel_timeseries(
        vol, atlas_labels_3d, atlas_affine, n_rois, tr_sec=tr, is_mni_space=is_mni, ref_native_3d=ref_native_3d
    )
    return ts, tmask, tr, mean_3d


def discover_bids_fmri_cohort(
    cohort_dir: Path,
    cohort_id: str,
    multiecho: bool,
    atlas_labels_3d: np.ndarray,
    atlas_affine: np.ndarray,
    n_rois: int,
    default_tes: list[float] | None = None,
) -> dict[str, dict[str, Any]]:
    arm_map = _read_participants_arms(cohort_dir)
    fmriprep_dir = cohort_dir / "derivatives" / "fmriprep"
    search_root = fmriprep_dir if fmriprep_dir.exists() and any(fmriprep_dir.glob("sub-*")) else cohort_dir
    sub_dirs = sorted(p for p in search_root.glob("sub-*") if p.is_dir())
    if not sub_dirs:
        raise FileNotFoundError(f"No BIDS `sub-*` directories found under `{search_root}`.")

    grouped: dict[str, dict[str, Any]] = {}
    tes = default_tes or [0.015, 0.034, 0.053]

    for sdir in sub_dirs:
        sid = sdir.name
        arm = _normalize_arm_label(arm_map.get(sid, "active"), cohort_id)
        ses_dirs = sorted(p for p in sdir.glob("ses-*") if p.is_dir())
        if len(ses_dirs) < 2:
            continue
        pre_ses = next((s for s in ses_dirs if _is_pre_session_name(s.name)), ses_dirs[0])
        post_ses = next((s for s in reversed(ses_dirs) if s != pre_ses and _is_post_session_name(s.name)), ses_dirs[-1])
        pre_func = pre_ses / "func" if (pre_ses / "func").exists() else pre_ses
        post_func = post_ses / "func" if (post_ses / "func").exists() else post_ses

        ts_pre, tm_pre, tr_pre, ref_3d = _load_single_or_multiecho_fmri_session(
            pre_func, multiecho, atlas_labels_3d, atlas_affine, n_rois, tes, ref_native_3d=None
        )
        ts_post, tm_post, _, _ = _load_single_or_multiecho_fmri_session(
            post_func, multiecho, atlas_labels_3d, atlas_affine, n_rois, tes, ref_native_3d=ref_3d
        )

        slot = grouped.setdefault(
            arm, {"subjects": [], "pre_ts": [], "pre_tmask": [], "post_ts": [], "post_tmask": [], "tr_sec": tr_pre}
        )
        slot["subjects"].append(sid)
        slot["pre_ts"].append(ts_pre)
        slot["pre_tmask"].append(tm_pre)
        slot["post_ts"].append(ts_post)
        slot["post_tmask"].append(tm_post)
    return grouped


def _read_brainvision_pure_python(vhdr_path: Path) -> tuple[np.ndarray, float, list[str]]:
    lines = vhdr_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    data_file = ""
    n_ch = 0
    s_int_us = 1000.0
    bin_fmt = "IEEE_FLOAT_32"
    ch_names: list[str] = []
    section = ""
    for line in lines:
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        if s.startswith("[") and s.endswith("]"):
            section = s[1:-1].strip().lower()
            continue
        if "=" not in s:
            continue
        k, v = [p.strip() for p in s.split("=", 1)]
        if section == "common infos":
            if k.lower() == "datafile":
                data_file = v
            elif k.lower() == "numberofchannels":
                n_ch = int(v)
            elif k.lower() == "samplinginterval":
                s_int_us = float(v)
        elif section == "binary infos" and k.lower() == "binaryformat":
            bin_fmt = v.upper()
        elif section == "channel infos" and k.lower().startswith("ch"):
            ch_names.append(v.split(",")[0].strip())

    eeg_bin = vhdr_path.parent / data_file
    dtype = np.float32 if "FLOAT" in bin_fmt else np.int16
    raw = np.fromfile(eeg_bin, dtype=dtype)
    n_t = raw.size // max(n_ch, 1)
    data = raw[: n_t * n_ch].reshape(n_t, n_ch).astype(np.float64)
    sfreq = 1.0e6 / max(s_int_us, 1.0)
    if len(ch_names) != n_ch:
        ch_names = [f"EEG{i+1:02d}" for i in range(n_ch)]
    return data, float(sfreq), ch_names


def load_eeg_bids_recording(eeg_path: Path, allow_phase2_authorized: bool = True) -> tuple[np.ndarray, float, list[str]]:
    suf = eeg_path.suffix.lower()
    if suf == ".npz":
        d = np.load(eeg_path, allow_pickle=True)
        ts = np.asarray(d["ts"], dtype=np.float64)
        sfreq = float(d["sfreq"]) if "sfreq" in d else 250.0
        ch = list(d["ch_names"]) if "ch_names" in d else [f"EEG{i+1:02d}" for i in range(ts.shape[1])]
        return ts, sfreq, ch
    try:
        return load_eeg_file_mne(eeg_path, allow_phase2_authorized=allow_phase2_authorized)
    except ImportError:
        if suf == ".vhdr":
            return _read_brainvision_pure_python(eeg_path)
        raise


def discover_bids_eeg_cohort(cohort_dir: Path) -> dict[str, dict[str, Any]]:
    arm_map = _read_participants_arms(cohort_dir)
    sub_dirs = sorted(p for p in cohort_dir.glob("sub-*") if p.is_dir())
    if not sub_dirs:
        raise FileNotFoundError(f"No BIDS `sub-*` directories found in `{cohort_dir}`.")

    exts = (".set", ".vhdr", ".edf", ".bdf", ".npz")
    grouped: dict[str, dict[str, Any]] = {}

    for sdir in sub_dirs:
        sid = sdir.name
        ses_dirs = sorted(p for p in sdir.glob("ses-*") if p.is_dir())
        if len(ses_dirs) < 2:
            continue
        arm = _normalize_arm_label(arm_map.get(sid, "active_2p0mA"), "ds009133")
        pre_ses = next((s for s in ses_dirs if _is_pre_session_name(s.name)), ses_dirs[0])
        post_ses = next((s for s in reversed(ses_dirs) if s != pre_ses and _is_post_session_name(s.name)), ses_dirs[-1])

        def _find_eeg(ses_d: Path) -> Path:
            ed = ses_d / "eeg" if (ses_d / "eeg").exists() else ses_d
            for ext in exts:
                hits = sorted(ed.glob(f"*eeg{ext}")) + sorted(ed.glob(f"*{ext}"))
                if hits:
                    return hits[0]
            raise FileNotFoundError(f"No EEG recording ({exts}) found in `{ed}`.")

        p_pre = _find_eeg(pre_ses)
        p_post = _find_eeg(post_ses)
        ts_pre, sf_pre, ch_pre = load_eeg_bids_recording(p_pre, allow_phase2_authorized=True)
        ts_post, sf_post, _ = load_eeg_bids_recording(p_post, allow_phase2_authorized=True)

        slot = grouped.setdefault(
            arm, {"subjects": [], "pre_ts": [], "post_ts": [], "sfreq": sf_pre, "ch_names": ch_pre}
        )
        slot["subjects"].append(sid)
        slot["pre_ts"].append(ts_pre)
        slot["post_ts"].append(ts_post)
        slot["sfreq"] = sf_post if sf_pre <= 0 else sf_pre
    return grouped


def fit_fmri_eb_twins_in_memory(
    pre_ts_list: list[np.ndarray],
    pre_tmask_list: list[np.ndarray],
    post_ts_list: list[np.ndarray],
    post_tmask_list: list[np.ndarray],
    tr_sec: float,
    C0: np.ndarray,
    C_tilde: np.ndarray,
    normative: NormativeReference | None,
    c_norm: float,
    eb_shrinkage_power: float,
    spectral_parity: bool,
) -> dict[str, Any]:
    n_s = len(pre_ts_list)
    n_rois = pre_ts_list[0].shape[1]
    triu = np.triu_indices(n_rois, k=1)

    S_list, M_list, fc_pre_list, fc_post_list, rhos = [], [], [], [], []
    for s in range(n_s):
        z_pre, x_pre, y_pre = _zscore_valid_frames(pre_ts_list[s], pre_tmask_list[s], n_rois)
        mid = len(z_pre) // 2
        if mid >= 15 and (len(z_pre) - mid) >= 15:
            _, f1 = _cov_and_fc(z_pre[:mid])
            _, f2 = _cov_and_fc(z_pre[mid:])
            r_half = float(np.corrcoef(f1[triu], f2[triu])[0, 1])
            if not np.isfinite(r_half):
                r_half = 0.30
        else:
            r_half = 0.30
        r_cl = max(r_half, 0.0256)
        rho_s = float(np.clip((2.0 * r_cl) / (1.0 + r_cl), 0.05, 0.98))
        S_hat, fc_hat = _cov_and_fc(z_pre)
        M_hat = _fit_ridge_transition(x_pre, y_pre, tr_sec, C0, ridge_alpha=0.30)
        z_post, _, _ = _zscore_valid_frames(post_ts_list[s], post_tmask_list[s], n_rois)
        _, fc_post = _cov_and_fc(z_post)

        S_list.append(S_hat)
        M_list.append(M_hat)
        fc_pre_list.append(fc_hat)
        fc_post_list.append(fc_post)
        rhos.append(rho_s)

    S_all = np.stack(S_list, axis=0)
    M_all = np.stack(M_list, axis=0)
    fc_pre_all = np.stack(fc_pre_list, axis=0)
    fc_post_all = np.stack(fc_post_list, axis=0)
    rhos_arr = np.asarray(rhos, dtype=np.float64)

    Sigma_bar = np.mean(S_all, axis=0)
    M_bar = np.mean(M_all, axis=0)
    fc_bar = np.mean(fc_pre_all, axis=0)

    use_norm = normative if (normative is not None and normative.fc0_norm_mean.shape[0] == n_rois) else None
    th_grp = compute_normative_theta_m_init(fc_bar, use_norm, c_norm) if use_norm is not None else np.ones(n_rois)
    grp_base, grp_clip = _baseline_from_cov_and_transition(
        Sigma_bar, M_bar, tr_sec=tr_sec, C_tilde=C_tilde, theta_M_init=th_grp, rho_reliability=float(np.mean(rhos_arr))
    )
    hm_subj = max(0.08, float(-max_real_eigenvalue(grp_base.J0))) if spectral_parity else 0.08

    eb_twins: list[V9Baseline] = []
    max_clip = float(grp_clip)
    fc_fit_rs: list[float] = []
    for s in range(n_s):
        th_s = compute_normative_theta_m_init(fc_pre_all[s], use_norm, c_norm) if use_norm is not None else np.ones(n_rois)
        w_eff = float(np.clip(rhos_arr[s] ** float(eb_shrinkage_power), 0.05, 0.98))
        b_s, cl_s = fit_eb_baseline_twin(
            S_all[s], M_all[s], Sigma_bar, M_bar, w_eff, tr_sec, C_tilde, theta_M_init=th_s, hurwitz_margin=hm_subj
        )
        eb_twins.append(b_s)
        max_clip = max(max_clip, float(cl_s))
        obs_m = mou_sample_at_dt(b_s.J0, b_s.Sigma_in0, tr_sec)
        fc_fit_rs.append(float(np.corrcoef(fc_pre_all[s][triu], obs_m["FC0"][triu])[0, 1]))

    return {
        "group_baseline": grp_base,
        "subject_eb_twins": eb_twins,
        "subject_fc0_pre": fc_pre_all,
        "subject_fc0_post": fc_post_all,
        "subject_rhos": rhos_arr,
        "gate_a_prescan": {
            "n_subjects": n_s,
            "n_rois": n_rois,
            "max_psd_clip": round(max_clip, 6),
            "all_strict_hurwitz": bool(all(max_real_eigenvalue(b.J0) < 0.0 for b in [grp_base, *eb_twins])),
            "mean_rho_reliability": round(float(np.mean(rhos_arr)), 4),
            "mean_fc0_fit_r": round(float(np.mean(fc_fit_rs)), 4),
        },
    }


def fit_eeg_eb_twins_in_memory(
    pre_ts_list: list[np.ndarray],
    post_ts_list: list[np.ndarray],
    sfreq_hz: float,
    band_hz: tuple[float, float] = (8.0, 13.0),
    downsample_hz: float = 100.0,
) -> dict[str, Any]:
    n_s = len(pre_ts_list)
    n_ch = pre_ts_list[0].shape[1]
    triu = np.triu_indices(n_ch, k=1)

    pre_envs, post_envs = [], []
    dt_sec = 1.0 / downsample_hz
    for s in range(n_s):
        env_pre, dt_sec = compute_eeg_band_envelope(pre_ts_list[s], sfreq_hz, band_hz=band_hz, downsample_to_hz=downsample_hz)
        env_post, _ = compute_eeg_band_envelope(post_ts_list[s], sfreq_hz, band_hz=band_hz, downsample_to_hz=downsample_hz)
        pre_envs.append(env_pre)
        post_envs.append(env_post)

    C0 = np.ones((n_ch, n_ch), dtype=np.float64)
    np.fill_diagonal(C0, 0.0)
    S_list, M_list, fc_pre_list, fc_post_list = [], [], [], []
    for s in range(n_s):
        zp = (pre_envs[s] - pre_envs[s].mean(axis=0, keepdims=True)) / np.maximum(pre_envs[s].std(axis=0, keepdims=True), 1e-6)
        zq = (post_envs[s] - post_envs[s].mean(axis=0, keepdims=True)) / np.maximum(post_envs[s].std(axis=0, keepdims=True), 1e-6)
        Sp, fcp = _cov_and_fc(zp)
        _, fcq = _cov_and_fc(zq)
        Mp = _fit_ridge_transition(zp[:-1], zp[1:], dt_sec, C0, ridge_alpha=0.20)
        S_list.append(Sp)
        M_list.append(Mp)
        fc_pre_list.append(fcp)
        fc_post_list.append(fcq)

    S_bar = np.mean(np.stack(S_list, axis=0), axis=0)
    M_bar = np.mean(np.stack(M_list, axis=0), axis=0)
    C_tilde = build_structural_gate_matrix(C0, n_ch, floor_eps=0.10, add_homotopic=False)
    h_margin = max(0.08, 0.005 / max(float(dt_sec), 1.0e-3))
    grp_base, grp_clip = _baseline_from_cov_and_transition(
        S_bar, M_bar, tr_sec=dt_sec, C_tilde=C_tilde, hurwitz_margin=h_margin,
        max_spectral_radius_M=0.98, min_eig_M_real=0.05, cov_diag_reg=0.02,
    )

    eb_twins: list[V9Baseline] = []
    rhos: list[float] = []
    fc_rs: list[float] = []
    max_clip = float(grp_clip)
    for s in range(n_s):
        b_s, rep_s = fit_eeg_mou_baseline(pre_envs[s], dt_sec=dt_sec, prior_cov=S_bar, prior_M=M_bar, spatial_prior=C0)
        eb_twins.append(b_s)
        rhos.append(float(rep_s["rho_s"]))
        fc_rs.append(float(rep_s["fc0_fit_r"]))
        max_clip = max(max_clip, float(rep_s["psd_clip_energy_frac"]))

    return {
        "group_baseline": grp_base,
        "subject_eb_twins": eb_twins,
        "subject_fc0_pre": np.stack(fc_pre_list, axis=0),
        "subject_fc0_post": np.stack(fc_post_list, axis=0),
        "subject_rhos": np.asarray(rhos, dtype=np.float64),
        "dt_sec": float(dt_sec),
        "gate_a_prescan": {
            "n_subjects": n_s,
            "n_channels": n_ch,
            "dt_sec": round(float(dt_sec), 5),
            "max_psd_clip": round(max_clip, 6),
            "all_strict_hurwitz": bool(all(max_real_eigenvalue(b.J0) < 0.0 for b in [grp_base, *eb_twins])),
            "mean_rho_reliability": round(float(np.mean(rhos)), 4),
            "mean_fc0_fit_r": round(float(np.mean(fc_rs)), 4),
        },
    }


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1.0e-12 or nb < 1.0e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _paired_stats(own: np.ndarray, ref: np.ndarray, lower_is_better: bool) -> dict[str, Any]:
    diff = own - ref
    mean_d = float(np.mean(diff))
    _, p_t = ttest_rel(own, ref) if len(diff) >= 2 else (0.0, 1.0)
    try:
        _, p_w = wilcoxon(diff) if len(diff) >= 2 and np.any(np.abs(diff) > 1e-15) else (0.0, 1.0)
    except Exception:
        p_w = 1.0
    bf = float(np.mean(diff < 0.0) if lower_is_better else np.mean(diff > 0.0))
    ok_dir = (mean_d < 0.0) if lower_is_better else (mean_d > 0.0)
    return {
        "mean_own": round(float(np.mean(own)), 6),
        "mean_ref": round(float(np.mean(ref)), 6),
        "mean_diff_own_minus_ref": round(mean_d, 7),
        "own_better_frac": round(bf, 4),
        "paired_t_p": round(float(p_t), 5) if np.isfinite(p_t) else 1.0,
        "wilcoxon_p": round(float(p_w), 5) if np.isfinite(p_w) else 1.0,
        "significant_p05": bool(ok_dir and float(p_w) < 0.05),
    }


def _swap_perm_p(metric_mat: np.ndarray, lower_is_better: bool, n_perm: int = 1000, seed: int = 202695) -> float:
    n = metric_mat.shape[0]
    if n < 2:
        return 1.0
    obs_diag = float(np.mean(np.diag(metric_mat)))
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    hits = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        val = float(np.mean(metric_mat[idx, perm]))
        if (val <= obs_diag) if lower_is_better else (val >= obs_diag):
            hits += 1
    return round(float((hits + 1) / (n_perm + 1)), 5)


def _build_arm_segments(
    baseline: V9Baseline,
    b_stim: np.ndarray,
    kappa_eff: float,
    is_focal_neuromod: bool,
    schedule: str,
    duration_days: float = 14.0,
    pulse_hours: float = 0.5,
    post_rest_hours: float = 0.0,
    focal_resolvent_damping: float = 0.0,
) -> list[V9SegmentSpec]:
    if abs(float(kappa_eff)) <= 1.0e-12 or float(np.max(np.abs(b_stim))) <= 1.0e-12:
        u_act = np.ones(baseline.n_rois, dtype=np.float64)
    elif is_focal_neuromod:
        u_act, _ = compute_linear_response_u_ext(
            baseline, b_stim, kappa_stim=abs(float(kappa_eff)), resolvent_damping=focal_resolvent_damping
        )
    else:
        mx = float(np.max(np.abs(b_stim)))
        u_act = drive_to_u_ext((b_stim / max(mx, 1.0e-12)) * abs(float(kappa_eff)))

    if schedule == "daily_pulsed":
        return [V9SegmentSpec(duration_days=duration_days, u_ext_active=u_act, mode="pulsed", pulse_days=pulse_hours / 24.0, cycle_days=1.0)]
    if schedule == "acute_rest":
        segs = [V9SegmentSpec(duration_days=pulse_hours / 24.0, u_ext_active=u_act, mode="continuous")]
        if post_rest_hours > 0.0:
            segs.append(V9SegmentSpec(duration_days=post_rest_hours / 24.0, u_ext_active=np.ones(baseline.n_rois), mode="continuous"))
        return segs
    return [V9SegmentSpec(duration_days=duration_days, u_ext_active=u_act, mode="continuous")]


def evaluate_external_arm_zero_shot(
    arm_id: str,
    subject_eb_twins: list[V9Baseline],
    group_baseline: V9Baseline,
    subject_fc0_pre: np.ndarray,
    subject_fc0_post: np.ndarray,
    subject_rhos: np.ndarray,
    segments_group: list[V9SegmentSpec],
    b_stim: np.ndarray,
    is_focal_neuromod: bool,
    target_nodes: list[int],
    locked_op_cfg: V9OperatorConfig,
    locked_m3_params: V9Parameters,
    locked_lin2r_params: V9Parameters,
    locked_kappa_0: float,
    normative: NormativeReference,
    rtm_target: str,
    focal_resolvent_damping: float = 0.0,
    run_baseline_swap: bool = True,
    n_swap_perm: int = 1000,
) -> dict[str, Any]:
    op = V9TwoStageSTCOperator(locked_op_cfg, max_doubling_iters=24, tol=1.0e-10)
    n_s, n_rois, _ = subject_fc0_pre.shape
    triu = np.triu_indices(n_rois, k=1)
    im, cm = circuit_edge_masks(n_rois, triu, np.asarray(target_nodes, dtype=int))
    tgt_m = im | cm

    norm_mean = normative.fc0_norm_mean if normative.fc0_norm_mean.shape[0] == n_rois else np.mean(subject_fc0_pre, axis=0)
    refs = compute_cohort_rtm_reference_per_subject(subject_fc0_pre, norm_mean, rtm_target=rtm_target)
    rtm_preds = np.stack(
        [predict_rtm_delta_fc0(subject_fc0_pre[s], float(subject_rhos[s]), refs[s], normative.gamma_rtm) for s in range(n_s)],
        axis=0,
    )
    obs_raw = (subject_fc0_post - subject_fc0_pre)[:, triu[0], triu[1]]
    obs_corr = obs_raw - rtm_preds[:, triu[0], triu[1]]

    tr_m3_g = op.rollout(group_baseline, segments_group, locked_m3_params, compute_lag_readouts=False)
    pred_m3_g = (tr_m3_g.FC0[-1] - tr_m3_g.FC0[0])[triu]
    tr_l2_g = op.rollout_linear_two_rate(group_baseline, segments_group, locked_lin2r_params, compute_lag_readouts=False)
    pred_l2_g = (tr_l2_g.FC0[-1] - tr_l2_g.FC0[0])[triu]

    grp_obs_corr = obs_corr.mean(axis=0)
    mse_rtm_wb = float(np.mean(grp_obs_corr**2))
    mse_m3_wb = float(np.mean((grp_obs_corr - pred_m3_g) ** 2))
    mse_l2_wb = float(np.mean((grp_obs_corr - pred_l2_g) ** 2))

    mse_rtm_tgt = float(np.mean(grp_obs_corr[tgt_m] ** 2))
    mse_m3_tgt = float(np.mean((grp_obs_corr[tgt_m] - pred_m3_g[tgt_m]) ** 2))
    mse_l2_tgt = float(np.mean((grp_obs_corr[tgt_m] - pred_l2_g[tgt_m]) ** 2))

    if n_s >= 2:
        sem_var_tgt = max(float(np.mean(np.var(obs_corr[:, tgt_m], axis=0, ddof=1)) / n_s), 1.0e-8)
    else:
        sem_var_tgt = max(mse_rtm_tgt, 1.0e-6)
    n_tgt_edges = int(np.sum(tgt_m))
    chi2_rtm = float(np.sum(grp_obs_corr[tgt_m] ** 2) / (sem_var_tgt * max(n_tgt_edges, 1)) * max(n_s, 1))
    chi2_m3 = float(np.sum((grp_obs_corr[tgt_m] - pred_m3_g[tgt_m]) ** 2) / (sem_var_tgt * max(n_tgt_edges, 1)) * max(n_s, 1))
    chi2_l2 = float(np.sum((grp_obs_corr[tgt_m] - pred_l2_g[tgt_m]) ** 2) / (sem_var_tgt * max(n_tgt_edges, 1)) * max(n_s, 1))
    bic_pen = max(math.log(max(n_s, 2)), 6.0)
    ebic_rtm = compute_chen_chen_ebic(chi2_rtm, 0, bic_pen)
    ebic_m3 = compute_chen_chen_ebic(chi2_m3, 3, bic_pen)
    ebic_l2 = compute_chen_chen_ebic(chi2_l2, 3, bic_pen)

    pers_summary: dict[str, Any] = {}
    if run_baseline_swap and n_s >= 2:
        pred_m3_sub = np.empty_like(obs_corr)
        for s, twin in enumerate(subject_eb_twins):
            if abs(float(locked_kappa_0)) <= 1.0e-12 or float(np.max(np.abs(b_stim))) <= 1.0e-12:
                u_s = np.ones(n_rois, dtype=np.float64)
            elif is_focal_neuromod:
                u_s, _ = compute_linear_response_u_ext(
                    twin, b_stim, kappa_stim=abs(float(locked_kappa_0)), resolvent_damping=focal_resolvent_damping
                )
            else:
                mx = float(np.max(np.abs(b_stim)))
                u_s = drive_to_u_ext((b_stim / max(mx, 1e-12)) * abs(float(locked_kappa_0)))
            segs_s = [
                V9SegmentSpec(
                    duration_days=seg.duration_days,
                    u_ext_active=u_s if not seg.is_zero_drive() else seg.u_ext_active,
                    mode=seg.mode, pulse_days=seg.pulse_days, cycle_days=seg.cycle_days,
                )
                for seg in segments_group
            ]
            tr_s = op.rollout(twin, segs_s, locked_m3_params, compute_lag_readouts=False)
            pred_m3_sub[s] = (tr_s.FC0[-1] - tr_s.FC0[0])[triu]

        wb_mat = np.empty((n_s, n_s), dtype=np.float64)
        tg_mat = np.empty((n_s, n_s), dtype=np.float64)
        cs_mat = np.empty((n_s, n_s), dtype=np.float64)
        for s in range(n_s):
            diff = obs_corr[s][None, :] - pred_m3_sub
            wb_mat[s] = np.mean(diff**2, axis=1)
            tg_mat[s] = np.mean(diff[:, tgt_m] ** 2, axis=1)
            o_n = float(np.linalg.norm(obs_corr[s]))
            p_n = np.linalg.norm(pred_m3_sub, axis=1)
            cs_mat[s] = (pred_m3_sub @ obs_corr[s]) / np.maximum(o_n * p_n, 1.0e-12)

        off_m = ~np.eye(n_s, dtype=bool)
        own_wb = np.diag(wb_mat)
        swp_wb = np.array([wb_mat[s, off_m[s]].mean() for s in range(n_s)])
        grp_wb = np.mean((obs_corr - pred_m3_g[None, :]) ** 2, axis=1)

        own_tg = np.diag(tg_mat)
        swp_tg = np.array([tg_mat[s, off_m[s]].mean() for s in range(n_s)])
        grp_tg = np.mean((obs_corr[:, tgt_m] - pred_m3_g[None, tgt_m]) ** 2, axis=1)

        own_cs = np.diag(cs_mat)
        swp_cs = np.array([cs_mat[s, off_m[s]].mean() for s in range(n_s)])
        grp_cs = (obs_corr @ pred_m3_g) / np.maximum(
            np.linalg.norm(obs_corr, axis=1) * max(float(np.linalg.norm(pred_m3_g)), 1.0e-12), 1.0e-12
        )

        pers_summary = {
            "n_subjects": n_s,
            "wb_own_vs_swp": {**_paired_stats(own_wb, swp_wb, True), "perm_p": _swap_perm_p(wb_mat, True, n_perm=n_swap_perm)},
            "wb_own_vs_grp": _paired_stats(own_wb, grp_wb, True),
            "tgt_own_vs_swp": {**_paired_stats(own_tg, swp_tg, True), "perm_p": _swap_perm_p(tg_mat, True, n_perm=n_swap_perm)},
            "tgt_own_vs_grp": _paired_stats(own_tg, grp_tg, True),
            "cos_own_vs_swp": {**_paired_stats(own_cs, swp_cs, False), "perm_p": _swap_perm_p(cs_mat, False, n_perm=n_swap_perm)},
            "cos_own_vs_grp": _paired_stats(own_cs, grp_cs, False),
        }

    return {
        "arm_id": arm_id,
        "n_subjects": n_s,
        "group_wb_mse_m0_rtm": round(mse_rtm_wb, 6),
        "group_wb_mse_m3_stc": round(mse_m3_wb, 6),
        "group_wb_mse_m_lin2r": round(mse_l2_wb, 6),
        "group_tgt_mse_m0_rtm": round(mse_rtm_tgt, 6),
        "group_tgt_mse_m3_stc": round(mse_m3_tgt, 6),
        "group_tgt_mse_m_lin2r": round(mse_l2_tgt, 6),
        "m3_pct_gain_vs_rtm_tgt": round(100.0 * (mse_rtm_tgt - mse_m3_tgt) / max(mse_rtm_tgt, 1.0e-12), 3),
        "m3_pct_gain_vs_lin2r_tgt": round(100.0 * (mse_l2_tgt - mse_m3_tgt) / max(mse_l2_tgt, 1.0e-12), 3),
        "m3_beats_rtm_tgt": bool(mse_m3_tgt < mse_rtm_tgt),
        "m3_beats_lin2r_tgt": bool(mse_m3_tgt < mse_l2_tgt),
        "cos_wb": round(_cosine(pred_m3_g, grp_obs_corr), 4),
        "cos_tgt": round(_cosine(pred_m3_g[tgt_m], grp_obs_corr[tgt_m]), 4),
        "delta_chi2_m3_vs_rtm": round(chi2_rtm - chi2_m3, 4),
        "delta_ebic_m3_vs_rtm": round(ebic_rtm - ebic_m3, 4),
        "delta_ebic_m3_vs_lin2r": round(ebic_l2 - ebic_m3, 4),
        "synaptic_ebic_positive": bool((ebic_rtm - ebic_m3) > 0.0),
        "max_abs_c": round(float(tr_m3_g.max_abs_c), 5),
        "obs_tgt_rms": round(float(np.sqrt(np.mean(grp_obs_corr[tgt_m] ** 2))), 6),
        "pred_tgt_rms": round(float(np.sqrt(np.mean(pred_m3_g[tgt_m] ** 2))), 6),
        "personalization": pers_summary,
        "_grp_obs_corr": grp_obs_corr,
        "_pred_m3_g": pred_m3_g,
        "_tgt_mask": tgt_m,
    }


def evaluate_active_vs_sham_did(
    rct_name: str,
    active_res: dict[str, Any],
    sham_res: dict[str, Any],
) -> dict[str, Any]:
    obs_did = active_res["_grp_obs_corr"] - sham_res["_grp_obs_corr"]
    pred_did = active_res["_pred_m3_g"]
    tgt_m = active_res["_tgt_mask"]
    mse0_tg = float(np.mean(obs_did[tgt_m] ** 2))
    mse1_tg = float(np.mean((obs_did[tgt_m] - pred_did[tgt_m]) ** 2))
    mse0_wb = float(np.mean(obs_did**2))
    mse1_wb = float(np.mean((obs_did - pred_did) ** 2))
    return {
        "rct": rct_name,
        "cos_tgt_did": round(_cosine(pred_did[tgt_m], obs_did[tgt_m]), 4),
        "cos_wb_did": round(_cosine(pred_did, obs_did), 4),
        "did_tgt_mse_null": round(mse0_tg, 6),
        "did_tgt_mse_m3": round(mse1_tg, 6),
        "did_tgt_pct_gain": round(100.0 * (mse0_tg - mse1_tg) / max(mse0_tg, 1.0e-12), 3),
        "did_wb_pct_gain": round(100.0 * (mse0_wb - mse1_wb) / max(mse0_wb, 1.0e-12), 3),
        "sham_synaptic_fa": bool(sham_res["synaptic_ebic_positive"]),
    }


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def compute_phase2_verdict(cohort_reports: dict[str, Any]) -> dict[str, Any]:
    r81 = cohort_reports.get("ds008174", {})
    r38 = cohort_reports.get("ds003823", {})
    r91 = cohort_reports.get("ds009133", {})

    sham_fa_count = sum(
        int(bool(r.get("did", {}).get("sham_synaptic_fa", False)))
        for r in (r81, r38, r91)
        if r
    )
    did_pos_count = sum(
        int(
            float(r.get("did", {}).get("did_tgt_pct_gain", -1.0)) > 0.0
            and float(r.get("did", {}).get("cos_tgt_did", -1.0)) > 0.0
        )
        for r in (r81, r38, r91)
        if r
    )
    m3_beats_both_count = sum(
        int(
            bool(r.get("active", {}).get("m3_beats_rtm_tgt", False))
            and bool(r.get("active", {}).get("m3_beats_lin2r_tgt", False))
        )
        for r in (r81, r38, r91)
        if r
    )

    p38 = r38.get("active", {}).get("personalization", {})
    pers_38_primary_pass = bool(
        p38.get("wb_own_vs_swp", {}).get("significant_p05", False)
        and p38.get("tgt_own_vs_swp", {}).get("significant_p05", False)
        and p38.get("tgt_own_vs_grp", {}).get("significant_p05", False)
    )
    pers_38_wb_grp_secondary = bool(
        p38.get("wb_own_vs_grp", {}).get("significant_p05", False)
        and p38.get("cos_own_vs_grp", {}).get("significant_p05", False)
    )
    eeg_dose_monotonic = bool(r91.get("dose_response", {}).get("obs_projected_monotonic_2p0_gt_0p3_gt_0p0", False))

    checks = {
        "zero_external_sham_fa": sham_fa_count == 0,
        "did_positive_at_least_2_of_3": did_pos_count >= 2,
        "m3_beats_rtm_and_lin2r_at_least_2_of_3": m3_beats_both_count >= 2,
        "ds003823_primary_personalization_pass": pers_38_primary_pass,
        "ds003823_secondary_wb_own_vs_grp_pass": pers_38_wb_grp_secondary,
        "ds009133_eeg_monotonic_dose_order": eeg_dose_monotonic,
    }
    outcome_a = bool(
        checks["zero_external_sham_fa"]
        and checks["did_positive_at_least_2_of_3"]
        and checks["m3_beats_rtm_and_lin2r_at_least_2_of_3"]
        and checks["ds003823_primary_personalization_pass"]
    )
    verdict = "OUTCOME_A_UNIVERSAL_LAW_CONFIRMED" if outcome_a else "OUTCOME_B_OBSERVABILITY_LIMIT_OR_FALSIFIED"
    return {
        "verdict": verdict,
        "no_v10_commitment": True,
        "sham_fa_count": f"{sham_fa_count}/3",
        "did_positive_rcts": f"{did_pos_count}/3",
        "m3_beats_rtm_and_lin2r_arms": f"{m3_beats_both_count}/3",
        "checks": checks,
    }


def _reconstruct_normative(locked_params: dict[str, Any], n_rois: int) -> NormativeReference:
    gamma_rtm = float(locked_params["rtm_calibration"]["gamma_rtm_used"])
    nr = locked_params.get("normative_reference", {})
    if nr and "fc0_norm_mean" in nr and len(nr["fc0_norm_mean"]) == n_rois:
        return NormativeReference(
            fc0_norm_mean=np.asarray(nr["fc0_norm_mean"], dtype=np.float64),
            nodal_strength_mean=np.asarray(nr["nodal_strength_mean"], dtype=np.float64),
            nodal_strength_std=np.asarray(nr["nodal_strength_std"], dtype=np.float64),
            n_healthy_subjects=int(nr.get("n_healthy_subjects", 0)),
            gamma_rtm=gamma_rtm,
        )
    return NormativeReference(
        fc0_norm_mean=np.eye(n_rois, dtype=np.float64),
        nodal_strength_mean=np.zeros(n_rois, dtype=np.float64),
        nodal_strength_std=np.ones(n_rois, dtype=np.float64),
        n_healthy_subjects=0,
        gamma_rtm=gamma_rtm,
    )


def run_phase2_external_evaluation(
    repo_root: Path,
    confirm_public_prereg_doi: str | None,
    external_data_dir: Path,
    out_dir: Path | None = None,
    atlas_override: tuple[np.ndarray, np.ndarray, int, np.ndarray] | None = None,
    require_all_core_files: bool = True,
    n_swap_perm: int = 1000,
) -> dict[str, Any]:
    manifest = assert_phase2_authorized(
        repo_root,
        confirm_public_prereg_doi,
        require_all_core_files=require_all_core_files,
    )
    lp = manifest["locked_params"]
    op_cfg = V9OperatorConfig(**lp["op_config"])
    ac = lp["atlas_config"]
    m3_params = V9Parameters(**lp["locked_models"]["M3_STC_Core"]["params"])
    lin2r_params = V9Parameters(**lp["locked_models"]["M_Lin2R"]["params"])
    kappa_0 = float(ac["kappa_0"])
    rtm_target = str(ac["rtm_target"])
    c_norm = float(ac["c_norm"])
    eb_pow = float(ac["eb_shrinkage_power"])
    spec_parity = bool(ac["spectral_parity"])
    res_damp = float(ac["focal_resolvent_damping"])
    s_floor = float(ac["structural_floor_eps"])

    if not external_data_dir.exists():
        raise FileNotFoundError(
            f"External data directory `{external_data_dir}` does not exist. "
            "Place `ds008174`, `ds003823`, and `ds009133` inside `data_v9_external/` before running Phase II."
        )

    if atlas_override is not None:
        atlas_labels_3d, atlas_affine, n_rois, C0_fmri = atlas_override
        atlas_obj = None
    else:
        atlas_obj = VolumetricSchaefer200Atlas(
            nii_path=repo_root / "data/atlases/Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz",
            dlabel_path=repo_root / "data/atlases/Schaefer2018_200Parcels_7Networks_order.dlabel.nii",
        )
        atlas_labels_3d = atlas_obj.labels_3d
        atlas_affine = atlas_obj.affine
        n_rois = atlas_obj.n_parcels
        C0_fmri = np.asarray(fetch_mica_mics_group_c0(200, cache_dir=repo_root / "data/atlases")["C0_cortical"], dtype=np.float64)

    C_tilde_fmri = build_structural_gate_matrix(C0_fmri, n_rois, floor_eps=s_floor, add_homotopic=(n_rois % 2 == 0))
    normative_fmri = _reconstruct_normative(lp, n_rois)

    cohort_reports: dict[str, Any] = {}

    d81 = external_data_dir / "ds008174"
    if d81.exists():
        spec81 = PHASE2_PROTOCOLS["ds008174"]
        custom_mni = None
        if (d81 / "target_mni.json").exists():
            custom_mni = [tuple(c) for c in json.loads((d81 / "target_mni.json").read_text(encoding="utf-8"))["mni_coords"]]
        tgt81 = get_ds008174_target_parcels(atlas_obj, custom_mni_coords=custom_mni, n_rois_fallback=n_rois)
        b81 = np.zeros(n_rois, dtype=np.float64)
        b81[tgt81] = float(spec81["polarity"])
        g81 = discover_bids_fmri_cohort(d81, "ds008174", False, atlas_labels_3d, atlas_affine, n_rois)

        act_b = fit_fmri_eb_twins_in_memory(
            g81["active"]["pre_ts"], g81["active"]["pre_tmask"], g81["active"]["post_ts"], g81["active"]["post_tmask"],
            g81["active"]["tr_sec"], C0_fmri, C_tilde_fmri, normative_fmri, c_norm, eb_pow, spec_parity,
        )
        segs_act = _build_arm_segments(
            act_b["group_baseline"], b81, kappa_0, True, spec81["schedule"],
            duration_days=spec81["duration_days"], pulse_hours=spec81["pulse_hours"], focal_resolvent_damping=res_damp,
        )
        res_act = evaluate_external_arm_zero_shot(
            "ds008174_active_cTBS", act_b["subject_eb_twins"], act_b["group_baseline"],
            act_b["subject_fc0_pre"], act_b["subject_fc0_post"], act_b["subject_rhos"],
            segs_act, b81, True, tgt81, op_cfg, m3_params, lin2r_params, kappa_0,
            normative_fmri, rtm_target, res_damp, run_baseline_swap=True, n_swap_perm=n_swap_perm,
        )

        shm_b = fit_fmri_eb_twins_in_memory(
            g81["sham"]["pre_ts"], g81["sham"]["pre_tmask"], g81["sham"]["post_ts"], g81["sham"]["post_tmask"],
            g81["sham"]["tr_sec"], C0_fmri, C_tilde_fmri, normative_fmri, c_norm, eb_pow, spec_parity,
        )
        segs_shm = _build_arm_segments(
            shm_b["group_baseline"], b81, kappa_0, True, spec81["schedule"],
            duration_days=spec81["duration_days"], pulse_hours=spec81["pulse_hours"], focal_resolvent_damping=res_damp,
        )
        res_shm = evaluate_external_arm_zero_shot(
            "ds008174_sham_cTBS", shm_b["subject_eb_twins"], shm_b["group_baseline"],
            shm_b["subject_fc0_pre"], shm_b["subject_fc0_post"], shm_b["subject_rhos"],
            segs_shm, b81, True, tgt81, op_cfg, m3_params, lin2r_params, kappa_0,
            normative_fmri, rtm_target, res_damp, run_baseline_swap=False, n_swap_perm=n_swap_perm,
        )
        did81 = evaluate_active_vs_sham_did("ds008174_cTBS_RCT", res_act, res_shm)
        cohort_reports["ds008174"] = {
            "protocol": spec81,
            "target_nodes": tgt81,
            "gate_a_prescan_active": act_b["gate_a_prescan"],
            "gate_a_prescan_sham": shm_b["gate_a_prescan"],
            "active": _strip_private(res_act),
            "sham": _strip_private(res_shm),
            "did": did81,
        }

    d38 = external_data_dir / "ds003823"
    if d38.exists():
        spec38 = PHASE2_PROTOCOLS["ds003823"]
        tgt38 = get_ds003823_autonomic_circuit_parcels(atlas_obj, n_rois_fallback=n_rois)
        b38 = np.zeros(n_rois, dtype=np.float64)
        b38[tgt38] = float(spec38["polarity"])
        g38 = discover_bids_fmri_cohort(
            d38, "ds003823", True, atlas_labels_3d, atlas_affine, n_rois, default_tes=spec38["default_echo_times_sec"]
        )

        act_b = fit_fmri_eb_twins_in_memory(
            g38["active"]["pre_ts"], g38["active"]["pre_tmask"], g38["active"]["post_ts"], g38["active"]["post_tmask"],
            g38["active"]["tr_sec"], C0_fmri, C_tilde_fmri, normative_fmri, c_norm, eb_pow, spec_parity,
        )
        segs_act = _build_arm_segments(
            act_b["group_baseline"], b38, kappa_0, False, spec38["schedule"],
            duration_days=spec38["duration_days"], pulse_hours=spec38["pulse_hours"], focal_resolvent_damping=res_damp,
        )
        res_act = evaluate_external_arm_zero_shot(
            "ds003823_active_HRV", act_b["subject_eb_twins"], act_b["group_baseline"],
            act_b["subject_fc0_pre"], act_b["subject_fc0_post"], act_b["subject_rhos"],
            segs_act, b38, False, tgt38, op_cfg, m3_params, lin2r_params, kappa_0,
            normative_fmri, rtm_target, res_damp, run_baseline_swap=True, n_swap_perm=n_swap_perm,
        )

        ctrl_b = fit_fmri_eb_twins_in_memory(
            g38["control"]["pre_ts"], g38["control"]["pre_tmask"], g38["control"]["post_ts"], g38["control"]["post_tmask"],
            g38["control"]["tr_sec"], C0_fmri, C_tilde_fmri, normative_fmri, c_norm, eb_pow, spec_parity,
        )
        segs_ctrl = _build_arm_segments(
            ctrl_b["group_baseline"], b38, kappa_0, False, spec38["schedule"],
            duration_days=spec38["duration_days"], pulse_hours=spec38["pulse_hours"], focal_resolvent_damping=res_damp,
        )
        res_ctrl = evaluate_external_arm_zero_shot(
            "ds003823_control_HRV", ctrl_b["subject_eb_twins"], ctrl_b["group_baseline"],
            ctrl_b["subject_fc0_pre"], ctrl_b["subject_fc0_post"], ctrl_b["subject_rhos"],
            segs_ctrl, b38, False, tgt38, op_cfg, m3_params, lin2r_params, kappa_0,
            normative_fmri, rtm_target, res_damp, run_baseline_swap=False, n_swap_perm=n_swap_perm,
        )
        did38 = evaluate_active_vs_sham_did("ds003823_HRV_RCT", res_act, res_ctrl)
        cohort_reports["ds003823"] = {
            "protocol": spec38,
            "target_nodes": tgt38,
            "gate_a_prescan_active": act_b["gate_a_prescan"],
            "gate_a_prescan_control": ctrl_b["gate_a_prescan"],
            "active": _strip_private(res_act),
            "control": _strip_private(res_ctrl),
            "did": did38,
        }

    d91 = external_data_dir / "ds009133"
    if d91.exists():
        spec91 = PHASE2_PROTOCOLS["ds009133"]
        g91 = discover_bids_eeg_cohort(d91)
        arm_results: dict[str, dict[str, Any]] = {}
        arm_gate_a: dict[str, dict[str, Any]] = {}

        for arm_key, dose_mA in spec91["dose_arms_mA"].items():
            if arm_key not in g91:
                continue
            slot = g91[arm_key]
            eb_b = fit_eeg_eb_twins_in_memory(
                slot["pre_ts"], slot["post_ts"], slot["sfreq"],
                band_hz=tuple(spec91["band_hz"]), downsample_hz=float(spec91["downsample_hz"]),
            )
            n_ch = eb_b["group_baseline"].n_rois
            ch_names = slot["ch_names"]
            frontal_idx = [i for i, ch in enumerate(ch_names) if any(tok in ch.upper() for tok in ("F3", "F4", "FP", "AF", "FC"))]
            tgt91 = frontal_idx if len(frontal_idx) >= 2 else list(range(max(2, n_ch // 4)))
            b91 = np.zeros(n_ch, dtype=np.float64)
            b91[tgt91] = float(spec91["polarity"])

            kappa_dose = linear_tdcs_dose_kappa(dose_mA, kappa_0_ref=kappa_0, ref_mA=float(spec91["dose_reference_mA"]))
            kappa_eval = kappa_0 if arm_key == "sham_0p0mA" else kappa_dose
            segs_arm = _build_arm_segments(
                eb_b["group_baseline"], b91, kappa_eval, True, spec91["schedule"],
                pulse_hours=float(spec91["pulse_hours"]), post_rest_hours=float(spec91["post_rest_hours"]),
                focal_resolvent_damping=res_damp,
            )
            norm_eeg = _reconstruct_normative(lp, n_ch)
            res_arm = evaluate_external_arm_zero_shot(
                f"ds009133_{arm_key}", eb_b["subject_eb_twins"], eb_b["group_baseline"],
                eb_b["subject_fc0_pre"], eb_b["subject_fc0_post"], eb_b["subject_rhos"],
                segs_arm, b91, True, tgt91, op_cfg, m3_params, lin2r_params, kappa_eval,
                norm_eeg, rtm_target, res_damp, run_baseline_swap=(arm_key == "active_2p0mA"), n_swap_perm=n_swap_perm,
            )
            res_arm["dose_mA"] = float(dose_mA)
            res_arm["kappa_dose_scaled"] = round(kappa_dose, 4)
            arm_results[arm_key] = res_arm
            arm_gate_a[arm_key] = eb_b["gate_a_prescan"]

        did91 = (
            evaluate_active_vs_sham_did("ds009133_tDCS_2p0mA_vs_Sham", arm_results["active_2p0mA"], arm_results["sham_0p0mA"])
            if ("active_2p0mA" in arm_results and "sham_0p0mA" in arm_results)
            else {}
        )

        dose_resp: dict[str, Any] = {}
        if all(k in arm_results for k in ("active_2p0mA", "minimal_0p3mA", "sham_0p0mA")):
            tgt_m = arm_results["active_2p0mA"]["_tgt_mask"]
            u_dir = arm_results["active_2p0mA"]["_pred_m3_g"][tgt_m]
            u_norm = max(float(np.linalg.norm(u_dir)), 1.0e-12)
            proj_by_arm = {
                k: round(float(np.dot(arm_results[k]["_grp_obs_corr"][tgt_m], u_dir) / u_norm), 6)
                for k in ("active_2p0mA", "minimal_0p3mA", "sham_0p0mA")
            }
            pred_mag_by_arm = {
                "active_2p0mA": arm_results["active_2p0mA"]["pred_tgt_rms"],
                "minimal_0p3mA": arm_results["minimal_0p3mA"]["pred_tgt_rms"],
                "sham_0p0mA": 0.0,
            }
            rho_sp, p_sp = spearmanr([2.0, 0.3, 0.0], [proj_by_arm["active_2p0mA"], proj_by_arm["minimal_0p3mA"], proj_by_arm["sham_0p0mA"]])
            dose_resp = {
                "kappa_scaling": {"active_2p0mA": 0.50, "minimal_0p3mA": 0.075, "sham_0p0mA": 0.0},
                "pred_tgt_rms_by_arm": pred_mag_by_arm,
                "obs_projected_shift_by_arm": proj_by_arm,
                "pred_monotonic_2p0_gt_0p3_gt_0p0": bool(pred_mag_by_arm["active_2p0mA"] > pred_mag_by_arm["minimal_0p3mA"] > pred_mag_by_arm["sham_0p0mA"]),
                "obs_projected_monotonic_2p0_gt_0p3_gt_0p0": bool(
                    proj_by_arm["active_2p0mA"] > proj_by_arm["minimal_0p3mA"] > proj_by_arm["sham_0p0mA"]
                ),
                "spearman_rho": round(float(rho_sp), 4) if np.isfinite(rho_sp) else 0.0,
                "spearman_p": round(float(p_sp), 4) if np.isfinite(p_sp) else 1.0,
            }

        cohort_reports["ds009133"] = {
            "protocol": spec91,
            "gate_a_prescan": arm_gate_a,
            "active": _strip_private(arm_results["active_2p0mA"]) if "active_2p0mA" in arm_results else {},
            "minimal_0p3mA": _strip_private(arm_results["minimal_0p3mA"]) if "minimal_0p3mA" in arm_results else {},
            "sham": _strip_private(arm_results["sham_0p0mA"]) if "sham_0p0mA" in arm_results else {},
            "did": did91,
            "dose_response": dose_resp,
        }

    verdict = compute_phase2_verdict(cohort_reports)
    out_path = out_dir or (repo_root / "results" / "v9_external")
    out_path.mkdir(parents=True, exist_ok=True)

    full_report = {
        "version": "LYCAST v9.0",
        "prereg_doi": manifest["doi"],
        "frozen_utc": manifest["frozen_utc"],
        "git_commit": manifest["git_commit"],
        "zero_refit_verified": True,
        "locked_m3_params": m3_params.model_dump(),
        "locked_lin2r_params": lin2r_params.model_dump(),
        "universal_kappa_0": kappa_0,
        "gamma_rtm": float(lp["rtm_calibration"]["gamma_rtm_used"]),
        "cohorts": cohort_reports,
        "verdict": verdict,
    }
    (out_path / "PHASE2_EXTERNAL_VERDICT.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    md_lines = [
        "# LYCAST v9.0 — Phase II Zero-Refit External Evaluation Report",
        "",
        f"- **Pre-Registration DOI:** `{manifest['doi']}`",
        f"- **Freeze UTC:** `{manifest['frozen_utc']}` | **Git Commit:** `{manifest['git_commit']}`",
        f"- **Immutable Verdict:** **`{verdict['verdict']}`**",
        f"- **External Sham/Control FA:** `{verdict['sham_fa_count']}` | **Positive RCT DiD:** `{verdict['did_positive_rcts']}` | **`M3` Beats RTM & Lin2R:** `{verdict['m3_beats_rtm_and_lin2r_arms']}`",
        "",
        "## Decision Criteria Summary",
        "",
        "```json",
        json.dumps(verdict, indent=2),
        "```",
    ]
    (out_path / "PHASE2_EXTERNAL_REPORT.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description="LYCAST v9.0 Phase II One-Shot External Evaluation (Firewalled).")
    parser.add_argument(
        "--confirm-public-prereg-doi",
        type=str,
        default=None,
        help="Public timestamped Zenodo or OSF pre-registration DOI (required alongside 100% SHA-256 match to FREEZE_LOG_V9.md).",
    )
    parser.add_argument(
        "--external-data-dir",
        type=Path,
        default=Path("data_v9_external"),
        help="Directory holding untouched Phase II external cohorts (ds008174, ds003823, ds009133).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for PHASE2_EXTERNAL_VERDICT.json and PHASE2_EXTERNAL_REPORT.md.",
    )
    args = parser.parse_args()

    rep = run_phase2_external_evaluation(
        repo_root=REPO_ROOT,
        confirm_public_prereg_doi=args.confirm_public_prereg_doi,
        external_data_dir=args.external_data_dir,
        out_dir=args.out_dir,
    )
    print(f"[Phase II] COMPLETE | DOI={rep['prereg_doi']} | VERDICT={rep['verdict']['verdict']}")


if __name__ == "__main__":
    main()
