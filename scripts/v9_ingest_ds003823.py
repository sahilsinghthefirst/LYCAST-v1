from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import struct
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import requests
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
from scipy.signal import butter, filtfilt

from brain_rewire.data.atlas import Nifti1Volume, VolumetricSchaefer200Atlas, _NIFTI1_DTYPE_MAP, _qform_to_affine
from brain_rewire_v9.experiments.phase2_external import combine_multiecho_t2star_optimal
from brain_rewire_v9.guards import assert_no_leaked_msc_subjects, assert_phase2_authorized

REPO_ROOT = Path(__file__).resolve().parents[1]
OPENNEURO_S3 = "https://s3.amazonaws.com/openneuro.org"

MIN_REG_NCC: float = 0.78
MAX_EMPTY_PARCELS: int = 5
MAX_MEAN_FD_MM: float = 0.50
MIN_KEPT_FRAMES: int = 60

_WORKER_ATLAS: VolumetricSchaefer200Atlas | None = None
_WORKER_TMPL_3D: np.ndarray | None = None
_WORKER_TMPL_AFF: np.ndarray | None = None
_HTTP_LOCAL = threading.local()


def _http_session() -> requests.Session:
    s = getattr(_HTTP_LOCAL, "sess", None)
    if s is None:
        s = requests.Session()
        ad = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8)
        s.mount("https://", ad)
        s.mount("http://", ad)
        _HTTP_LOCAL.sess = s
    return s


def _download_bytes_retry(url: str, retries: int = 10) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            r = _http_session().get(url, timeout=(15, 60))
            r.raise_for_status()
            return r.content
        except Exception as exc:
            last_exc = exc
            _HTTP_LOCAL.sess = None
            time.sleep(min(2.0 * (attempt + 1), 12.0))
    raise RuntimeError(f"Failed to download {url}: {last_exc}")


def _parse_nifti1_bytes(raw_bytes: bytes) -> Nifti1Volume:
    is_gz = len(raw_bytes) >= 2 and raw_bytes[:2] == b"\x1f\x8b"
    raw = gzip.decompress(raw_bytes) if is_gz else raw_bytes
    if len(raw) < 348:
        raise ValueError("NIfTI buffer too small.")
    sizeof_hdr = struct.unpack("<i", raw[:4])[0]
    endian = "<" if sizeof_hdr == 348 else ">"
    dims = struct.unpack(f"{endian}8h", raw[40:56])
    ndim = int(dims[0])
    shape = tuple(int(dims[i]) for i in range(1, ndim + 1))
    datatype = struct.unpack(f"{endian}h", raw[70:72])[0]
    pixdim = struct.unpack(f"{endian}8f", raw[76:108])
    vox_offset = int(struct.unpack(f"{endian}f", raw[108:112])[0])
    scl_slope, scl_inter = struct.unpack(f"{endian}ff", raw[112:120])
    sform_code = struct.unpack(f"{endian}h", raw[254:256])[0]
    if sform_code > 0:
        r0 = struct.unpack(f"{endian}4f", raw[280:296])
        r1 = struct.unpack(f"{endian}4f", raw[296:312])
        r2 = struct.unpack(f"{endian}4f", raw[312:328])
        affine = np.array([r0, r1, r2, (0.0, 0.0, 0.0, 1.0)], dtype=np.float64)
    else:
        affine = _qform_to_affine(raw, endian)
    dtype = np.dtype(_NIFTI1_DTYPE_MAP[datatype]).newbyteorder(endian)
    arr = np.frombuffer(raw, dtype=dtype, count=int(np.prod(shape)), offset=vox_offset).reshape(shape, order="F")
    arr_f32 = arr.astype(np.float32, copy=True)
    if np.isfinite(scl_slope) and scl_slope not in (0.0, 1.0):
        arr_f32 *= np.float32(scl_slope)
    if np.isfinite(scl_inter) and scl_inter != 0.0:
        arr_f32 += np.float32(scl_inter)
    tr_sec = float(pixdim[4]) if ndim >= 4 and pixdim[4] > 0 else 0.0
    return Nifti1Volume(
        data=arr_f32, affine=affine, pixdim=(float(pixdim[1]), float(pixdim[2]), float(pixdim[3]), tr_sec), tr_sec=tr_sec
    )


def _bias_flatten_epi(vol3d: np.ndarray) -> np.ndarray:
    v = np.maximum(np.asarray(vol3d, dtype=np.float64), 0.0)
    pos = v[v > 0]
    if pos.size < 100:
        return v
    p95 = float(np.percentile(pos, 95))
    brain_vals = v[v > 0.25 * p95]
    if brain_vals.size < 100:
        return v
    med = float(np.median(brain_vals))
    if med <= 1.0e-8:
        return v
    v_cl = np.minimum(v, 1.35 * med)
    mask = (v_cl > 0.22 * med).astype(np.float64)
    num = gaussian_filter(v_cl * mask, sigma=4.0)
    den = gaussian_filter(mask, sigma=4.0) + 1.0e-6
    bias = np.clip(np.where(den > 0.10, num / den, med), 0.40 * med, 1.80 * med)
    return v_cl * (med / bias)


def _build_centered_affine(params: np.ndarray, c_fixed_mm: np.ndarray, c_moving_mm: np.ndarray) -> np.ndarray:
    tx, ty, tz = float(params[0]), float(params[1]), float(params[2])
    rx, ry, rz = np.deg2rad([float(params[3]), float(params[4]), float(params[5])])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    M = Rz @ Ry @ Rx
    if len(params) >= 12:
        sc = np.exp(np.clip(params[6:9], -0.25, 0.25))
        sh = np.clip(params[9:12], -0.15, 0.15)
        S_mat = np.array([[sc[0], sh[0], sh[1]], [0.0, sc[1], sh[2]], [0.0, 0.0, sc[2]]], dtype=np.float64)
        M = M @ S_mat
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = M
    T[:3, 3] = c_moving_mm + np.array([tx, ty, tz], dtype=np.float64) - (M @ c_fixed_mm)
    return T


def _brain_centroid_mm(vol3d: np.ndarray, affine: np.ndarray) -> np.ndarray:
    v = np.maximum(vol3d.astype(np.float64), 0.0)
    pos = v[v > 0]
    if pos.size == 0:
        ijk = np.array(vol3d.shape, dtype=np.float64) * 0.5
    else:
        thr = float(np.percentile(pos, 98)) * 0.30
        mask = v >= thr
        coords = np.argwhere(mask)
        w = v[mask]
        ijk = (coords * w[:, None]).sum(axis=0) / max(float(w.sum()), 1.0e-12)
    return (affine[:3, :3] @ ijk) + affine[:3, 3]


def _register_epi_to_template(
    moving_3d: np.ndarray,
    moving_affine: np.ndarray,
    fixed_3d: np.ndarray,
    fixed_affine: np.ndarray,
    dof: int = 12,
) -> tuple[np.ndarray, float]:
    inv_mov = np.linalg.inv(moving_affine)
    c_fix = _brain_centroid_mm(fixed_3d, fixed_affine)
    c_mov = _brain_centroid_mm(moving_3d, moving_affine)

    f_pos = fixed_3d[fixed_3d > 0]
    f_norm = np.clip(fixed_3d.astype(np.float64) / max(float(np.percentile(f_pos, 98)) if f_pos.size > 0 else 1.0, 1e-6), 0.0, 1.5)
    m_pos = moving_3d[moving_3d > 0]
    m_norm = np.clip(moving_3d.astype(np.float64) / max(float(np.percentile(m_pos, 98)) if m_pos.size > 0 else 1.0, 1e-6), 0.0, 1.5)

    f_s1, m_s1 = gaussian_filter(f_norm, sigma=1.4), gaussian_filter(m_norm, sigma=1.0)
    f_s2, m_s2 = gaussian_filter(f_norm, sigma=0.7), gaussian_filter(m_norm, sigma=0.5)

    def _grid(vf: np.ndarray, stride: int) -> tuple[np.ndarray, np.ndarray]:
        sub = vf[::stride, ::stride, ::stride]
        ijk = np.argwhere(sub > 0.18) * stride
        xyz = (ijk @ fixed_affine[:3, :3].T) + fixed_affine[:3, 3]
        vals = vf[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        vc = vals - vals.mean()
        return xyz, vc / (np.linalg.norm(vc) + 1e-12)

    xyz_c, f_c = _grid(f_s1, 2)
    xyz_f, f_f = _grid(f_s2, 1)

    def _neg_ncc(params: np.ndarray, xyz_mm: np.ndarray, f_u: np.ndarray, mv: np.ndarray) -> float:
        T_mm = _build_centered_affine(params, c_fix, c_mov)
        A_vox = inv_mov @ T_mm
        pts = (xyz_mm @ A_vox[:3, :3].T) + A_vox[:3, 3]
        samp = map_coordinates(mv, [pts[:, 0], pts[:, 1], pts[:, 2]], order=1, mode="constant", cval=0.0)
        sc = samp - samp.mean()
        nrm = float(np.linalg.norm(sc))
        return 0.0 if nrm < 1e-8 else -float(np.dot(f_u, sc) / nrm)

    b6 = [(-35.0, 35.0)] * 3 + [(-22.0, 22.0)] * 3
    res6 = minimize(_neg_ncc, np.zeros(6), args=(xyz_c, f_c, m_s1), method="Powell", bounds=b6, options={"xtol": 0.4, "ftol": 1e-3, "maxiter": 60})
    best_p = res6.x
    if dof >= 12:
        b12 = b6 + [(-0.22, 0.22)] * 3 + [(-0.12, 0.12)] * 3
        res12 = minimize(_neg_ncc, np.concatenate([best_p, np.zeros(6)]), args=(xyz_f, f_f, m_s2), method="Powell", bounds=b12, options={"xtol": 0.2, "ftol": 5e-4, "maxiter": 80})
        best_p, best_ncc = res12.x, float(-res12.fun)
    else:
        res6f = minimize(_neg_ncc, best_p, args=(xyz_f, f_f, m_s2), method="Powell", bounds=b6, options={"xtol": 0.15, "ftol": 5e-4, "maxiter": 40})
        best_p, best_ncc = res6f.x, float(-res6f.fun)

    T_f2m = _build_centered_affine(best_p, c_fix, c_mov)
    return np.linalg.inv(T_f2m) @ moving_affine, best_ncc


def _estimate_6dof_fd_mm(vol: Nifti1Volume, drop_initial: int = 4) -> float:
    data = vol.data
    if data.ndim != 4 or data.shape[3] < drop_initial + 8:
        return 0.0
    sub = data[::2, ::2, ::2, drop_initial:].astype(np.float64)
    nx, ny, nz, _ = sub.shape
    ref = sub.mean(axis=3)
    pos = ref[ref > 0]
    if pos.size < 100:
        return 0.0
    mask = ref > 0.30 * float(np.percentile(pos, 95))
    if int(mask.sum()) < 80:
        return 0.0
    vx, vy, vz = max(float(vol.pixdim[0]) * 2.0, 1.0), max(float(vol.pixdim[1]) * 2.0, 1.0), max(float(vol.pixdim[2]) * 2.0, 1.0)
    gx, gy, gz = np.gradient(ref, vx, vy, vz)
    ii, jj, kk = np.indices((nx, ny, nz), dtype=np.float64)
    x, y, z = (ii - 0.5 * nx) * vx, (jj - 0.5 * ny) * vy, (kk - 0.5 * nz) * vz
    J = np.column_stack([gx[mask], gy[mask], gz[mask], (y * gz - z * gy)[mask], (z * gx - x * gz)[mask], (x * gy - y * gx)[mask], ref[mask], np.ones(int(mask.sum()))])
    try:
        motion = np.linalg.solve(J.T @ J + 1e-3 * np.eye(8), J.T @ (sub[mask, :] - ref[mask, None])).T[:, :6]
    except np.linalg.LinAlgError:
        return 0.0
    dm = np.diff(motion, axis=0)
    fd = np.sum(np.abs(dm[:, :3]), axis=1) + 50.0 * np.sum(np.abs(dm[:, 3:]), axis=1)
    return float(np.median(fd)) if fd.size > 0 else 0.0


def _parcellate_and_clean_mni(
    vol: Nifti1Volume,
    affine_to_mni: np.ndarray,
    atlas: VolumetricSchaefer200Atlas,
    tr_sec: float,
    drop_initial: int = 5,
) -> tuple[np.ndarray, np.ndarray, int]:
    nt_tot = vol.data.shape[3]
    drop = min(drop_initial, max(nt_tot - 40, 0))
    d4 = vol.data[:, :, :, drop:].astype(np.float64)
    nx, ny, nz, nt = d4.shape

    ii, jj, kk = np.indices((nx, ny, nz), dtype=np.float64)
    vox_flat = np.column_stack([ii.ravel(order="F"), jj.ravel(order="F"), kk.ravel(order="F")])
    xyz_mni = (vox_flat @ affine_to_mni[:3, :3].T) + affine_to_mni[:3, 3]
    ijk_a = np.rint((xyz_mni @ atlas.inv_affine[:3, :3].T) + atlas.inv_affine[:3, 3]).astype(int)
    sx, sy, sz = atlas.labels_3d.shape
    inb = (
        (ijk_a[:, 0] >= 0) & (ijk_a[:, 0] < sx)
        & (ijk_a[:, 1] >= 0) & (ijk_a[:, 1] < sy)
        & (ijk_a[:, 2] >= 0) & (ijk_a[:, 2] < sz)
    )
    lbls = np.zeros(len(vox_flat), dtype=np.int32)
    lbls[inb] = atlas.labels_3d[ijk_a[inb, 0], ijk_a[inb, 1], ijk_a[inb, 2]]

    flat_2d = d4.reshape((nx * ny * nz, nt), order="F")
    raw_ts = np.zeros((nt, 200), dtype=np.float64)
    n_empty = 0
    for pid in range(1, 201):
        idx_p = np.flatnonzero(lbls == pid)
        if idx_p.size == 0:
            n_empty += 1
            continue
        raw_ts[:, pid - 1] = flat_2d[idx_p].mean(axis=0)

    mean_img = d4.mean(axis=3)
    pos_m = mean_img[mean_img > 0]
    p98 = float(np.percentile(pos_m, 98)) if pos_m.size > 0 else 1.0
    wmcsf_vox = np.flatnonzero(((mean_img > 0.30 * p98).ravel(order="F")) & (lbls == 0))

    t_lin = np.linspace(-1.0, 1.0, nt, dtype=np.float64)
    regs: list[np.ndarray] = [np.ones(nt), t_lin, t_lin * t_lin]
    if wmcsf_vox.size >= 30:
        if wmcsf_vox.size > 2000:
            wmcsf_vox = wmcsf_vox[:: max(1, wmcsf_vox.size // 2000)][:2000]
        W = flat_2d[wmcsf_vox].T
        W = W - W.mean(axis=0, keepdims=True)
        sd_w = np.std(W, axis=0, keepdims=True)
        keep_w = sd_w[0] > 1.0e-5
        if int(keep_w.sum()) >= 10:
            u_svd, _, _ = np.linalg.svd(W[:, keep_w] / sd_w[:, keep_w], full_matrices=False)
            for k in range(min(5, u_svd.shape[1])):
                regs.append(u_svd[:, k])

    diffs = np.diff(raw_ts, axis=0)
    dvars = np.sqrt(np.mean(diffs * diffs, axis=1))
    med = float(np.median(dvars))
    mad = max(float(np.median(np.abs(dvars - med))) * 1.4826, 1.0e-6)
    tmask = np.ones(nt, dtype=bool)
    tmask[np.flatnonzero((dvars - med) / mad > 3.5) + 1] = False
    if int(tmask.sum()) < int(0.60 * nt):
        tmask[:] = True

    X = np.column_stack(regs)
    beta, _, _, _ = np.linalg.lstsq(X[tmask], raw_ts[tmask], rcond=None)
    cleaned = raw_ts - X @ beta

    nyq = 0.5 / float(tr_sec)
    lo, hi = min(0.01 / nyq, 0.45), min(0.10 / nyq, 0.90)
    if hi > lo + 1.0e-3:
        b_f, a_f = butter(4, [lo, hi], btype="band")
        cleaned = filtfilt(b_f, a_f, cleaned, axis=0)

    return cleaned.astype(np.float32), tmask, n_empty


def _init_worker(atlas_nii: str, atlas_dlabel: str, tmpl_path: str) -> None:
    global _WORKER_ATLAS, _WORKER_TMPL_3D, _WORKER_TMPL_AFF
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    _WORKER_ATLAS = VolumetricSchaefer200Atlas(nii_path=atlas_nii, dlabel_path=atlas_dlabel)
    t = np.load(tmpl_path)
    _WORKER_TMPL_3D = np.asarray(t["template"], dtype=np.float64)
    _WORKER_TMPL_AFF = np.asarray(t["affine"], dtype=np.float64)


def _save_npz_atomic(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _process_subject(task: tuple[str, str, str]) -> dict[str, Any]:
    sid, condition, out_root_s = task
    assert _WORKER_ATLAS is not None and _WORKER_TMPL_3D is not None and _WORKER_TMPL_AFF is not None
    assert_no_leaked_msc_subjects([sid])
    out_root = Path(out_root_s)
    p_pre = out_root / sid / "ses-pre" / "func" / f"{sid}_ses-pre_task-rest_schaefer200.npz"
    p_post = out_root / sid / "ses-post" / "func" / f"{sid}_ses-post_task-rest_schaefer200.npz"

    if p_pre.exists() and p_post.exists():
        d0 = np.load(p_pre, allow_pickle=True)
        d1 = np.load(p_post, allow_pickle=True)
        qc_ok = bool(d0["qc_pass"]) and bool(d1["qc_pass"])
        return {
            "subject": sid, "condition": condition, "status": "cached", "qc_pass": qc_ok,
            "reg_ncc_mni": float(d0["reg_ncc_mni"]), "reg_ncc_post": float(d1["reg_ncc_within"]),
            "fd_pre": float(d0["mean_fd_mm"]), "fd_post": float(d1["mean_fd_mm"]),
            "empty_pre": int(d0["n_empty_parcels"]), "empty_post": int(d1["n_empty_parcels"]),
            "kept_pre": int(d0["n_frames_kept"]), "kept_post": int(d1["n_frames_kept"]),
        }

    t0 = time.perf_counter()

    def _fetch_multiecho_session(ses: str) -> tuple[Nifti1Volume, np.ndarray, float, float]:
        vols, tes = [], []
        tr_sec = 2.4
        for e in (1, 2, 3):
            base_u = f"{OPENNEURO_S3}/ds003823/{sid}/{ses}/func/{sid}_{ses}_task-rest_echo-{e}_bold"
            side = json.loads(_download_bytes_retry(f"{base_u}.json").decode("utf-8"))
            tes.append(float(side.get("EchoTime", [0.018, 0.03559, 0.05318][e - 1])))
            tr_sec = float(side.get("RepetitionTime", tr_sec))
            vols.append(_parse_nifti1_bytes(_download_bytes_retry(f"{base_u}.nii.gz")))
        nt = min(v.data.shape[3] for v in vols)
        comb_4d, t2s = combine_multiecho_t2star_optimal([v.data[:, :, :, :nt] for v in vols], tes)
        ref_v = vols[1]
        echo2_mean = _bias_flatten_epi(ref_v.data[:, :, :, 5:nt].mean(axis=3))
        med_t2s_ms = float(np.median(t2s[t2s > 0.011]) * 1000.0) if np.any(t2s > 0.011) else 45.0
        out_v = Nifti1Volume(data=comb_4d, affine=ref_v.affine, pixdim=ref_v.pixdim, tr_sec=tr_sec)
        return out_v, echo2_mean, tr_sec, med_t2s_ms

    try:
        v_pre, mean_pre, tr_pre, t2_pre = _fetch_multiecho_session("ses-pre")
        aff_pre_mni, ncc_mni = _register_epi_to_template(mean_pre, v_pre.affine, _WORKER_TMPL_3D, _WORKER_TMPL_AFF, dof=12)
        fd_pre = _estimate_6dof_fd_mm(v_pre)
        ts_pre, tm_pre, emp_pre = _parcellate_and_clean_mni(v_pre, aff_pre_mni, _WORKER_ATLAS, tr_pre)

        v_post, mean_post, tr_post, t2_post = _fetch_multiecho_session("ses-post")
        aff_post_to_pre, ncc_within = _register_epi_to_template(mean_post, v_post.affine, mean_pre, v_pre.affine, dof=6)
        aff_post_mni = aff_pre_mni @ np.linalg.inv(v_pre.affine) @ aff_post_to_pre
        fd_post = _estimate_6dof_fd_mm(v_post)
        ts_post, tm_post, emp_post = _parcellate_and_clean_mni(v_post, aff_post_mni, _WORKER_ATLAS, tr_post)

        kept_pre, kept_post = int(tm_pre.sum()), int(tm_post.sum())
        qc_ok = (
            ncc_mni >= MIN_REG_NCC
            and emp_pre <= MAX_EMPTY_PARCELS
            and emp_post <= MAX_EMPTY_PARCELS
            and fd_pre <= MAX_MEAN_FD_MM
            and fd_post <= MAX_MEAN_FD_MM
            and kept_pre >= MIN_KEPT_FRAMES
            and kept_post >= MIN_KEPT_FRAMES
        )
        _save_npz_atomic(
            p_pre, ts=ts_pre, tmask=tm_pre, tr_sec=np.float64(tr_pre),
            reg_ncc_mni=np.float64(ncc_mni), reg_ncc_within=np.float64(1.0),
            mean_fd_mm=np.float64(fd_pre), n_empty_parcels=np.int32(emp_pre),
            n_frames_kept=np.int32(kept_pre), med_t2star_ms=np.float64(t2_pre), qc_pass=np.bool_(qc_ok),
        )
        _save_npz_atomic(
            p_post, ts=ts_post, tmask=tm_post, tr_sec=np.float64(tr_post),
            reg_ncc_mni=np.float64(ncc_mni), reg_ncc_within=np.float64(ncc_within),
            mean_fd_mm=np.float64(fd_post), n_empty_parcels=np.int32(emp_post),
            n_frames_kept=np.int32(kept_post), med_t2star_ms=np.float64(t2_post), qc_pass=np.bool_(qc_ok),
        )
        return {
            "subject": sid, "condition": condition, "status": "ok", "qc_pass": qc_ok,
            "reg_ncc_mni": round(ncc_mni, 4), "reg_ncc_post": round(ncc_within, 4),
            "fd_pre": round(fd_pre, 4), "fd_post": round(fd_post, 4),
            "empty_pre": emp_pre, "empty_post": emp_post,
            "kept_pre": kept_pre, "kept_post": kept_post,
            "med_t2star_ms": round(0.5 * (t2_pre + t2_post), 2),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
    except Exception as exc:
        return {"subject": sid, "condition": condition, "status": f"error: {type(exc).__name__}: {exc}", "qc_pass": False}


def main() -> None:
    parser = argparse.ArgumentParser(description="Authorized Phase II streaming multi-echo S3 ingestion for ds003823.")
    parser.add_argument("--confirm-public-prereg-doi", type=str, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for smoke testing (0 = all paired subjects).")
    args = parser.parse_args()

    auth = assert_phase2_authorized(REPO_ROOT, args.confirm_public_prereg_doi, require_all_core_files=True)
    print(f"[Ingest ds003823] Authorized under DOI={auth['doi']} (13/13 SHA-256 verified).", flush=True)

    out_root = REPO_ROOT / "data_v9_external" / "ds003823"
    out_root.mkdir(parents=True, exist_ok=True)

    ptsv_raw = _download_bytes_retry(f"{OPENNEURO_S3}/ds003823/participants.tsv").decode("utf-8")
    (out_root / "participants_openneuro_raw.tsv").write_text(ptsv_raw, encoding="utf-8")

    tasks: list[tuple[str, str, str]] = []
    reader = csv.DictReader(ptsv_raw.splitlines(), delimiter="\t")
    for row in reader:
        sid = (row.get("participant_id") or "").strip()
        cond = (row.get("condition") or "").strip()
        if row.get("ses-pre_task-rest") == "1" and row.get("ses-post_task-rest") == "1" and cond in ("increase_HRV", "decrease_HRV"):
            tasks.append((sid, cond, str(out_root)))

    if args.limit > 0:
        tasks = tasks[: args.limit]
    print(f"[Ingest ds003823] Streaming {len(tasks)} paired 3-echo resting-fMRI subjects ({args.workers} workers)...", flush=True)

    atlas_nii = str(REPO_ROOT / "data/atlases/Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz")
    atlas_dlabel = str(REPO_ROOT / "data/atlases/Schaefer2018_200Parcels_7Networks_order.dlabel.nii")
    tmpl_path = str(REPO_ROOT / "data/atlases/mni152_epi_template_2p5mm.npz")

    t_start = time.perf_counter()
    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(tasks), 8),
        initializer=_init_worker,
        initargs=(atlas_nii, atlas_dlabel, tmpl_path),
    ) as ex:
        futs = [ex.submit(_process_subject, tk) for tk in tasks]
        for idx, fut in enumerate(as_completed(futs), start=1):
            rec = fut.result()
            records.append(rec)
            if idx % 10 == 0 or idx == len(tasks) or not rec["qc_pass"]:
                n_ok = sum(int(r["qc_pass"]) for r in records)
                print(
                    f"  [{idx:3d}/{len(tasks)}] {rec['subject']} ({rec['condition']}) | status={rec['status']} | "
                    f"qc={rec['qc_pass']} | ncc={rec.get('reg_ncc_mni', 0):.3f}/{rec.get('reg_ncc_post', 0):.3f} | "
                    f"fd={rec.get('fd_pre', 0):.3f}/{rec.get('fd_post', 0):.3f} | pass_so_far={n_ok}/{idx} ({time.perf_counter()-t_start:.0f}s)",
                    flush=True,
                )

    records.sort(key=lambda r: r["subject"])
    passed = [r for r in records if r["qc_pass"]]

    excl_dir = out_root / "_qc_excluded"
    for r in records:
        if not r["qc_pass"]:
            sdir = out_root / r["subject"]
            if sdir.exists():
                excl_dir.mkdir(parents=True, exist_ok=True)
                target = excl_dir / r["subject"]
                if target.exists():
                    import shutil
                    shutil.rmtree(target)
                sdir.rename(target)

    lines = ["participant_id\tcondition"] + [f"{r['subject']}\t{r['condition']}" for r in passed]
    (out_root / "participants.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    n_act = sum(int(r["condition"] == "increase_HRV") for r in passed)
    n_ctl = sum(int(r["condition"] == "decrease_HRV") for r in passed)
    manifest = {
        "dataset": "ds003823",
        "doi": "10.18112/openneuro.ds003823.v1.3.5",
        "prereg_doi": auth["doi"],
        "n_paired_attempted": len(records),
        "n_qc_passed": len(passed),
        "n_active_increase_HRV": n_act,
        "n_control_decrease_HRV": n_ctl,
        "mean_reg_ncc_mni": round(float(np.mean([r["reg_ncc_mni"] for r in passed])), 4) if passed else 0.0,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "subjects": records,
    }
    (out_root / "ingest_qc_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[Ingest ds003823] COMPLETE in {manifest['elapsed_sec']}s | QC PASS={len(passed)}/{len(records)} "
        f"(Active={n_act}, Control={n_ctl}) | mean MNI NCC={manifest['mean_reg_ncc_mni']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
