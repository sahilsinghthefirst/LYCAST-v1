from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from brain_rewire.data.atlas import CAST_SUBJECTS, VolumetricSchaefer200Atlas
from brain_rewire.experiments.cohorts import build_v8_joint11_cohorts
from brain_rewire.experiments.gate_b import PREREG_V8_OP_CFG
from brain_rewire.stc.inversion import (
    V8CohortObservation,
    _circuit_edge_masks,
    _extract_v8_delta_vector,
    calibrate_v8_cohort_channel_scales,
    compute_unbiased_redistribution_stats,
)
from brain_rewire.stc.operator import V8_NESTED_MODELS, V8Parameters, V8TwoStageSTCOperator

ETA_GRID = np.array([0.0, 0.35, 0.85, 1.55, 2.55, 4.0], dtype=np.float64)
ALP_GRID = np.array([0.0, 0.8, 2.0, 3.6, 6.2, 12.0], dtype=np.float64)
GAM_GRID = np.array([0.0, 0.35, 0.9, 1.95, 2.9, 4.0], dtype=np.float64)


def _cohort_cluster_keys(cohort_id: str) -> list[tuple[str, str]]:
    if cohort_id == "ds002766_cast":
        return [("ds002766", s) for s in CAST_SUBJECTS]
    if cohort_id == "ds007022_training":
        root, ad_root = Path("data/parcellated/ds007022"), Path("results/v4/e2/adapters/ds007022")
        sess = ("ses-0", "ses-1", "ses-2", "ses-3", "ses-4", "ses-5")
        out = []
        for grp in ("Braille", "Music"):
            for sdir in sorted(p for p in (root / grp).iterdir() if p.is_dir()):
                if (ad_root / f"{grp}_{sdir.name}_mou_baseline_schaefer200.npz").exists() and all(
                    (sdir / f"{se}_schaefer200.npz").exists() for se in sess
                ):
                    out.append(("ds007022", f"{grp}_{sdir.name}"))
        return out
    if cohort_id == "scidata2025_rtms":
        root, ad_root = Path("data/parcellated/scidata2025_rtms"), Path("results/v4/e2/adapters/scidata2025_rtms")
        man = json.loads((root / "manifest_scidata2025.json").read_text(encoding="utf-8"))
        arms = ("function_specific_10Hz_rTMS", "hand_hotspot_10Hz_rTMS")
        return [
            ("scidata2025", r["subject"])
            for r in man["subjects"]
            if r.get("arm") in arms
            and (root / r["subject"] / "pre_schaefer200.npz").exists()
            and (root / r["subject"] / "post_schaefer200.npz").exists()
            and (ad_root / f"{r['subject']}_mou_baseline_schaefer200.npz").exists()
        ]
    if cohort_id in ("ds006693_aOFC_cTBS", "ds006693_pOFC_cTBS"):
        arm = "aOFC" if "aOFC" in cohort_id else "pOFC"
        root, ad_root = Path("data/v6_parcellated/ds006693"), Path("results/v6/e2/adapters/ds006693")
        man = json.loads((root / "manifest_ds006693.json").read_text(encoding="utf-8"))
        out = []
        for r in man["subjects"]:
            if not r.get("qc_pass") or r.get("group") != arm:
                continue
            sub = r["subject"]
            p_d0, ad_p = root / sub / "ses-D0_schaefer200.npz", ad_root / f"{sub}_mou_baseline_schaefer200.npz"
            post = [
                root / sub / f"{se}_schaefer200.npz"
                for se, si in r.get("sessions", {}).items()
                if si.get("role") in ("active_CS_D1", "active_SC_D2") and (root / sub / f"{se}_schaefer200.npz").exists()
            ]
            if p_d0.exists() and ad_p.exists() and post:
                out.append(("ds006693", sub))
        return out
    if cohort_id in ("ds005598_reward_motor", "ds005598_visuomotor_rot"):
        paradigm = "reward_motor" if "reward" in cohort_id else "visuomotor_rot"
        pre_r, post_r = ("ses-01_RLbaseline", "ses-01_RLlearning") if paradigm == "reward_motor" else ("ses-02_rightbaseline", "ses-02_rightlearning")
        root, ad_root = Path("data/v6_parcellated/ds005598"), Path("results/v6/e2/adapters/ds005598")
        man = json.loads((root / "manifest_ds005598.json").read_text(encoding="utf-8"))
        return [
            ("ds005598", r["subject"])
            for r in man["subjects"]
            if r.get("qc_pass")
            and (root / r["subject"] / f"{pre_r}_schaefer200.npz").exists()
            and (root / r["subject"] / f"{post_r}_schaefer200.npz").exists()
            and (ad_root / f"{paradigm}_{r['subject']}_mou_baseline_schaefer200.npz").exists()
        ]
    if cohort_id == "ds008064_trd_rtms":
        root, ad_root = Path("data/v7_parcellated/ds008064"), Path("results/v7/e2/adapters/ds008064")
        man = json.loads((root / "manifest_ds008064.json").read_text(encoding="utf-8"))
        return [
            ("ds008064", r["subject"])
            for r in man["subjects"]
            if r.get("qc_pass")
            and (root / r["subject"] / "ses-1_rest_schaefer200.npz").exists()
            and (root / r["subject"] / "ses-2_rest_schaefer200.npz").exists()
            and (ad_root / f"trd_rtms_{r['subject']}_mou_baseline_schaefer200.npz").exists()
        ]
    if cohort_id.startswith("ds001927_"):
        site = cohort_id.split("_")[1]
        root, ad_root = Path("data/v7_parcellated/ds001927"), Path("results/v7/e2/adapters/ds001927")
        man = json.loads((root / "manifest_ds001927.json").read_text(encoding="utf-8"))
        return [
            ("ds001927", r["subject"])
            for r in man["subjects"]
            if r.get("qc_pass")
            and (root / r["subject"] / f"ses-{site}_restpre_schaefer200.npz").exists()
            and (root / r["subject"] / f"ses-{site}_restpost_schaefer200.npz").exists()
            and (ad_root / f"{site}_{r['subject']}_mou_baseline_schaefer200.npz").exists()
        ]
    raise ValueError(cohort_id)


def _extract_raw_channels(
    fc0: np.ndarray, alff: np.ndarray, asym: np.ndarray,
    frz_fc0: np.ndarray, frz_alff: np.ndarray, frz_asym: np.ndarray,
    eval_indices: list[int], pre_indices: list[int],
    triu: tuple[np.ndarray, np.ndarray],
    intra_m: np.ndarray, cross_m: np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray]:
    idx, pre = np.asarray(eval_indices, dtype=int), np.asarray(pre_indices, dtype=int)
    la, laf = np.log(np.maximum(alff, 1e-12)), np.log(np.maximum(frz_alff, 1e-12))
    dfc0 = (fc0[idx] - fc0[pre].mean(axis=0, keepdims=True)) - (frz_fc0[idx] - frz_fc0[pre].mean(axis=0, keepdims=True))
    dal = (la[idx] - la[pre].mean(axis=0, keepdims=True)) - (laf[idx] - laf[pre].mean(axis=0, keepdims=True))
    das = (asym[idx] - asym[pre].mean(axis=0, keepdims=True)) - (frz_asym[idx] - frz_asym[pre].mean(axis=0, keepdims=True))
    f_triu = dfc0[:, triu[0], triu[1]]
    a_triu = das[:, triu[0], triu[1]]
    net_m = dfc0.mean(axis=0)[triu]
    red = np.array([float(np.var(net_m[intra_m])), float(np.var(net_m[cross_m]))], dtype=np.float64)
    n_t = len(idx)
    if n_t >= 4:
        mid = n_t // 2
        w1, w2 = float(np.sqrt(mid)), float(np.sqrt(n_t - mid))
        blocks = [
            w1 * f_triu[:mid].mean(axis=0), w1 * dal[:mid].mean(axis=0), w1 * a_triu[:mid].mean(axis=0),
            w2 * f_triu[mid:].mean(axis=0), w2 * dal[mid:].mean(axis=0), w2 * a_triu[mid:].mean(axis=0),
        ]
    else:
        w = float(np.sqrt(max(n_t, 1)))
        blocks = [w * f_triu.mean(axis=0), w * dal.mean(axis=0), w * a_triu.mean(axis=0)]
    return blocks, red


_GSTATE: dict[str, Any] = {}


def _init_grid_worker() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    atlas = VolumetricSchaefer200Atlas()
    cohs = build_v8_joint11_cohorts("linresp", atlas)
    op = V8TwoStageSTCOperator(PREREG_V8_OP_CFG, max_doubling_iters=24, tol=1.0e-10)
    p_null = V8Parameters(eta=0.0, alpha=0.0, beta=0.0, gamma=0.0, rho=0.5, lam_act=0.0)
    triu = np.triu_indices(200, k=1)
    frz_l, msk_l, cl_l, es_l = [], [], [], []
    for c in cohs:
        c.subject_fc0_obs = None
        c.subject_alff_obs = None
        c.subject_fc_lag_asym_obs = None
        cl = max(max(c.eval_indices), max(c.pre_indices)) + 1
        es = set(c.pre_indices) | set(c.eval_indices)
        frz_l.append(op.rollout(c.baseline, c.segments[: cl - 1], p_null, obs_u_ext=None if c.obs_u_ext is None else c.obs_u_ext[:cl], sample_tr_sec=c.tr_sec, lag_readout_indices=es))
        msk_l.append(_circuit_edge_masks(200, triu, c.get_active_nodes()))
        cl_l.append(cl); es_l.append(es)
    _GSTATE.update({"cohs": cohs, "op": op, "triu": triu, "frz": frz_l, "msk": msk_l, "cl": cl_l, "es": es_l})


def _grid_point_worker(task: tuple[Any, dict[str, float]]) -> tuple[Any, list[tuple[list[np.ndarray], np.ndarray]]]:
    key, p_dict = task
    op: V8TwoStageSTCOperator = _GSTATE["op"]
    cohs = _GSTATE["cohs"]
    p = V8Parameters(**p_dict)
    out = []
    for i, c in enumerate(cohs):
        tr = op.rollout(
            c.baseline, c.segments[: _GSTATE["cl"][i] - 1], p,
            obs_u_ext=None if c.obs_u_ext is None else c.obs_u_ext[: _GSTATE["cl"][i]],
            sample_tr_sec=c.tr_sec, lag_readout_indices=_GSTATE["es"][i],
        )
        im, cm = _GSTATE["msk"][i]
        blks, red = _extract_raw_channels(
            tr.FC0, tr.ALFF, tr.FC_lag_asym, _GSTATE["frz"][i].FC0, _GSTATE["frz"][i].ALFF, _GSTATE["frz"][i].FC_lag_asym,
            c.eval_indices, c.pre_indices, _GSTATE["triu"], im, cm,
        )
        out.append(([b.astype(np.float32) for b in blks], red))
    return key, out


def _apply_sign_flips(
    cohs: list[V8CohortObservation], frz_list: list[Any], ckeys_list: list[list[tuple[str, str]]],
    sign_map: dict[tuple[str, str], float],
) -> list[V8CohortObservation]:
    out = []
    for coh, frz, ckeys in zip(cohs, frz_list, ckeys_list):
        ev, pre = np.asarray(coh.eval_indices, dtype=int), np.asarray(coh.pre_indices, dtype=int)
        sfc, sal, sas = coh.subject_fc0_obs.copy(), coh.subject_alff_obs.copy(), coh.subject_fc_lag_asym_obs.copy()
        frz_dfc = frz.FC0[ev] - frz.FC0[pre].mean(axis=0, keepdims=True)
        frz_la = np.log(np.maximum(frz.ALFF, 1e-12))
        frz_dal = frz_la[ev] - frz_la[pre].mean(axis=0, keepdims=True)
        frz_das = frz.FC_lag_asym[ev] - frz.FC_lag_asym[pre].mean(axis=0, keepdims=True)
        for s in range(sfc.shape[0]):
            if sign_map[ckeys[s]] > 0.0:
                continue
            p_fc = sfc[s, pre].mean(axis=0, keepdims=True)
            p_la = np.log(np.maximum(sal[s, pre], 1e-12)).mean(axis=0, keepdims=True)
            p_as = sas[s, pre].mean(axis=0, keepdims=True)
            sfc[s, ev] = np.clip(p_fc + frz_dfc - ((sfc[s, ev] - p_fc) - frz_dfc), -1.0, 1.0)
            sal[s, ev] = np.exp(p_la + frz_dal - ((np.log(np.maximum(sal[s, ev], 1e-12)) - p_la) - frz_dal))
            sas[s, ev] = p_as + frz_das - ((sas[s, ev] - p_as) - frz_das)
        out.append(
            V8CohortObservation(
                cohort_id=coh.cohort_id, baseline=coh.baseline, segments=coh.segments,
                eval_indices=coh.eval_indices, pre_indices=coh.pre_indices,
                fc0_obs=sfc.mean(axis=0), alff_obs=sal.mean(axis=0), fc_lag_asym_obs=sas.mean(axis=0),
                obs_u_ext=coh.obs_u_ext, has_active_obs_drive=coh.has_active_obs_drive,
                subject_fc0_obs=sfc, subject_alff_obs=sal, subject_fc_lag_asym_obs=sas,
                target_nodes=coh.target_nodes, tr_sec=coh.tr_sec,
                n_effective_scans=coh.n_effective_scans, channel_weights=coh.channel_weights,
                baseline_difference=coh.baseline_difference,
            )
        )
    return out


def compute_exact_ebic_tables() -> dict[str, Any]:
    e3 = json.loads(Path("results/v8/e3/v8_e3_joint_inversion_report.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    for key in ("joint7_nested_inversion", "joint11_nested_inversion", "diagnostic1_direct_uniform_joint7", "diagnostic1_direct_uniform_joint11"):
        inv = e3[key]
        bic_pen = float(inv["bic_penalty_per_param"])
        chi2_0 = float(inv["models"]["M0_Null"]["chi2"])
        rows = {}
        for m in V8_NESTED_MODELS:
            md = inv["models"][m]
            k = int(md["k"])
            c2 = float(md["chi2"])
            ebic_coded = c2 + k * (bic_pen + math.log(5.0))
            ebic_cc = c2 + k * bic_pen + math.log(math.comb(5, k))
            rows[m] = {
                "k": k,
                "delta_chi2": round(float(md["delta_chi2_vs_null"]), 4),
                "delta_bic": round(float(md["delta_bic_vs_null"]), 4),
                "delta_ebic_coded": round(chi2_0 - ebic_coded, 4),
                "delta_ebic_chen_chen_2008": round(chi2_0 - ebic_cc, 4),
                "penalty_coded": round(k * (bic_pen + math.log(5.0)), 4),
                "penalty_chen_chen_2008": round(k * bic_pen + math.log(math.comb(5, k)), 4),
            }
        out[key] = {
            "n_effective_scans": inv["n_effective_scans"],
            "bic_pen_per_param": bic_pen,
            "winner_ebic_coded": max(V8_NESTED_MODELS, key=lambda m: rows[m]["delta_ebic_coded"]),
            "winner_ebic_chen_chen_2008": max(V8_NESTED_MODELS, key=lambda m: rows[m]["delta_ebic_chen_chen_2008"]),
            "models": rows,
        }
    return out


def _build_linear_manifold(cohs_11: list[V8CohortObservation], workers: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    ne, na, ng = len(ETA_GRID), len(ALP_GRID), len(GAM_GRID)
    tasks: list[tuple[Any, dict[str, float]]] = []
    for ie, ev in enumerate(ETA_GRID):
        for ig, gv in enumerate(GAM_GRID):
            if ie == 0 and ig == 0:
                continue
            a_indices = [0] if ie == 0 else list(range(na))
            for ia in a_indices:
                tasks.append(((ie, ia, ig), {"eta": float(ev), "alpha": float(ALP_GRID[ia]), "beta": 0.0, "gamma": float(gv), "rho": 0.5, "lam_act": 0.0}))

    basis_specs = [
        ("b0", {"eta": 0.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.8, "rho": 0.5, "lam_act": 0.0}),
        ("b1", {"eta": 1.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.0, "rho": 0.5, "lam_act": 0.0}),
        ("b2", {"eta": 1.0, "alpha": 2.2, "beta": 0.0, "gamma": 0.0, "rho": 0.5, "lam_act": 0.0}),
        ("b3", {"eta": 1.0, "alpha": 2.2, "beta": 0.9, "gamma": 0.8, "rho": 0.1, "lam_act": 0.0}),
        ("b4", {"eta": 1.0, "alpha": 2.2, "beta": 0.9, "gamma": 0.8, "rho": 0.9, "lam_act": 0.0}),
        ("b5", {"eta": 1.0, "alpha": 2.2, "beta": 0.9, "gamma": 0.8, "rho": 0.5, "lam_act": 0.0}),
    ]
    for bk, bp in basis_specs:
        tasks.append((bk, bp))

    print(f"[Audit 4] Building exact 11-cohort 6x6x6 ODE manifold ({len(tasks)} unique solves on {workers} workers)...", flush=True)
    raw_grid: dict[Any, list[tuple[list[np.ndarray], np.ndarray]]] = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_grid_worker) as ex:
        done = 0
        for fut in as_completed([ex.submit(_grid_point_worker, tk) for tk in tasks]):
            k, val = fut.result()
            raw_grid[k] = val
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"  [Grid] {done}/{len(tasks)} solved ({time.perf_counter() - t0:.1f}s)", flush=True)

    ref_entry = raw_grid[(0, 0, 1)]
    zero_entry = [([np.zeros_like(b) for b in blks], np.zeros(2, dtype=np.float64)) for blks, _ in ref_entry]

    cohort_models: list[dict[str, Any]] = []
    max_svd_rel_err = 0.0
    grid_pts_3d = np.array([(ETA_GRID[ie], ALP_GRID[ia], GAM_GRID[ig]) for ie in range(ne) for ia in range(na) for ig in range(ng)], dtype=np.float64)

    for ci, coh in enumerate(cohs_11):
        n_blks = len(ref_entry[ci][0])
        blk_models = []
        for bi in range(n_blks):
            dim_b = ref_entry[ci][0][bi].shape[0]
            mat = np.zeros((ne * na * ng, dim_b), dtype=np.float64)
            idx_flat = 0
            for ie in range(ne):
                for ia in range(na):
                    for ig in range(ng):
                        if ie == 0 and ig == 0:
                            vec = zero_entry[ci][0][bi]
                        elif ie == 0:
                            vec = raw_grid[(0, 0, ig)][ci][0][bi]
                        else:
                            vec = raw_grid[(ie, ia, ig)][ci][0][bi]
                        mat[idx_flat] = vec
                        idx_flat += 1
            U, s, Vt = np.linalg.svd(mat, full_matrices=False)
            if s[0] > 1.0e-12:
                r = int(max(1, np.sum(s > 1.0e-9 * s[0])))
                Q = Vt[:r].T.copy()
                coords_flat = U[:, :r] * s[:r][None, :]
                rel_e = float(np.sqrt(np.sum(s[r:] ** 2)) / max(np.sqrt(np.sum(s**2)), 1e-12)) if r < len(s) else 0.0
                max_svd_rel_err = max(max_svd_rel_err, rel_e)
            else:
                Q = np.zeros((dim_b, 1), dtype=np.float64)
                coords_flat = np.zeros((ne * na * ng, 1), dtype=np.float64)
            interp = RegularGridInterpolator((ETA_GRID, ALP_GRID, GAM_GRID), coords_flat.reshape(ne, na, ng, -1), method="linear", bounds_error=False, fill_value=None)
            blk_models.append({"Q": Q, "coords_flat": coords_flat, "interp": interp, "channel_idx": bi % 3})

        red_flat = np.zeros((ne * na * ng, 2), dtype=np.float64)
        idx_flat = 0
        for ie in range(ne):
            for ia in range(na):
                for ig in range(ng):
                    if ie == 0 and ig == 0:
                        rv = zero_entry[ci][1]
                    elif ie == 0:
                        rv = raw_grid[(0, 0, ig)][ci][1]
                    else:
                        rv = raw_grid[(ie, ia, ig)][ci][1]
                    red_flat[idx_flat] = rv
                    idx_flat += 1
        red_interp = RegularGridInterpolator((ETA_GRID, ALP_GRID, GAM_GRID), red_flat.reshape(ne, na, ng, 2), method="linear", bounds_error=False, fill_value=None)
        cohort_models.append({"cohort_id": coh.cohort_id, "blocks": blk_models, "red_flat": red_flat, "red_interp": red_interp})

    basis_raw = [raw_grid[f"b{k}"] for k in range(6)]
    print(f"[Audit 4] Exact full-rank manifold built in {time.perf_counter() - t0:.1f}s (max SVD rel err={max_svd_rel_err:.2e})", flush=True)
    return {
        "cohort_models": cohort_models,
        "grid_pts_3d": grid_pts_3d,
        "basis_raw": basis_raw,
        "max_svd_rel_err": max_svd_rel_err,
        "grid_elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def _whiten_blocks_full(blks: list[np.ndarray], red: np.ndarray, sc: tuple[float, float, float], cw: tuple[float, float, float, float], r_se: tuple[float, float], r_lev: float) -> np.ndarray:
    parts = [blks[bi].astype(np.float64) / sc[bi % 3] * cw[bi % 3] for bi in range(len(blks))]
    r_v = np.array([r_lev * cw[3] * (float(red[0]) / max(r_se[0], 1e-6)), r_lev * cw[3] * (float(red[1]) / max(r_se[1], 1e-6))], dtype=np.float64)
    return np.concatenate(parts + [r_v])


def _run_suite_perms(
    suite_name: str,
    cohs: list[V8CohortObservation],
    frz_list: list[Any],
    masks_list: list[tuple[np.ndarray, np.ndarray]],
    models: list[dict[str, Any]],
    grid_pts_3d: np.ndarray,
    basis_raw: list[list[tuple[list[np.ndarray], np.ndarray]]],
    n_perm: int,
    workers: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    triu = np.triu_indices(200, k=1)
    r_lev = float(np.sqrt(100.0))
    ckeys_list = [_cohort_cluster_keys(c.cohort_id) for c in cohs]
    unique_clusters = sorted(set(k for kl in ckeys_list for k in kl))
    n_c = len(cohs)
    n_grid = grid_pts_3d.shape[0]
    m1_mask = (grid_pts_3d[:, 0] == 0.0) & (grid_pts_3d[:, 1] == 0.0)
    m2_mask = grid_pts_3d[:, 1] == 0.0

    def _fit_one(perm_idx: int) -> dict[str, Any]:
        if perm_idx < 0:
            cohs_p = cohs
        else:
            rng = np.random.default_rng(20260404 + perm_idx * 1009)
            signs = rng.choice([-1.0, 1.0], size=len(unique_clusters))
            cohs_p = _apply_sign_flips(cohs, frz_list, ckeys_list, {k: float(s) for k, s in zip(unique_clusters, signs)})

        scales_l, red_l, y_parts, slices = [], [], [], []
        q_obs_parts, grid_pred_parts = [], []
        pos = 0
        for i, coh in enumerate(cohs_p):
            frz = frz_list[i]
            im, cm = masks_list[i]
            sc, _ = calibrate_v8_cohort_channel_scales(coh, frz, triu, single_baseline_alff_floor=0.05)
            rs = compute_unbiased_redistribution_stats(coh.fc0_obs, coh.subject_fc0_obs, frz.FC0, coh.eval_indices, coh.pre_indices, triu, im, cm, True)
            yc = _extract_v8_delta_vector(
                coh.fc0_obs, coh.alff_obs, coh.fc_lag_asym_obs, frz.FC0, frz.ALFF, frz.FC_lag_asym,
                coh.eval_indices, sc, coh.channel_weights, triu, im, cm,
                (rs["se_intra"], rs["se_cross"]), r_lev, pre_indices=coh.pre_indices,
                baseline_difference=True, override_redistr_vals=(rs["unbiased_var_intra"], rs["unbiased_var_cross"]),
            )
            blks_obs, _ = _extract_raw_channels(coh.fc0_obs, coh.alff_obs, coh.fc_lag_asym_obs, frz.FC0, frz.ALFF, frz.FC_lag_asym, coh.eval_indices, coh.pre_indices, triu, im, cm)
            for bi, blk in enumerate(models[i]["blocks"]):
                ci_b = blk["channel_idx"]
                w_sc = coh.channel_weights[ci_b] / sc[ci_b]
                q_obs_parts.append((blk["Q"].T @ blks_obs[bi]) * w_sc)
                grid_pred_parts.append(blk["coords_flat"] * w_sc)
            r_se = (max(rs["se_intra"], 1e-6), max(rs["se_cross"], 1e-6))
            q_obs_parts.append(np.array([r_lev * coh.channel_weights[3] * rs["unbiased_var_intra"] / r_se[0], r_lev * coh.channel_weights[3] * rs["unbiased_var_cross"] / r_se[1]]))
            grid_pred_parts.append(np.column_stack([r_lev * coh.channel_weights[3] * models[i]["red_flat"][:, 0] / r_se[0], r_lev * coh.channel_weights[3] * models[i]["red_flat"][:, 1] / r_se[1]]))

            scales_l.append(sc); red_l.append(rs); y_parts.append(yc)
            slices.append(slice(pos, pos + len(yc))); pos += len(yc)

        q_obs_vec = np.concatenate(q_obs_parts)
        G_mat = np.hstack(grid_pred_parts)
        rss_q_null = float(np.dot(q_obs_vec, q_obs_vec))

        B_cols = [
            np.concatenate([_whiten_blocks_full(basis_raw[b][i][0], basis_raw[b][i][1], scales_l[i], cohs[i].channel_weights, (red_l[i]["se_intra"], red_l[i]["se_cross"]), r_lev) for i in range(n_c)])
            for b in range(6)
        ]
        U_raw, s_raw, _ = np.linalg.svd(np.column_stack(B_cols), full_matrices=False)
        keep_r = min(max(5, int(np.sum(s_raw > 1.0e-6 * max(s_raw[0], 1.0e-12)))), U_raw.shape[1], 6)
        U_pool = U_raw[:, :keep_r]
        d_pool = U_pool.shape[1]

        v_proj_subj_sem = 0.0
        for i, coh in enumerate(cohs_p):
            frz, sc, rs, sl = frz_list[i], scales_l[i], red_l[i], slices[i]
            im, cm = masks_list[i]
            ns = coh.subject_fc0_obs.shape[0]
            p_i, p_c = rs["pseudo_intra"], rs["pseudo_cross"]
            sv = np.stack([
                _extract_v8_delta_vector(
                    coh.subject_fc0_obs[s], coh.subject_alff_obs[s], coh.subject_fc_lag_asym_obs[s],
                    frz.FC0, frz.ALFF, frz.FC_lag_asym, coh.eval_indices, sc, coh.channel_weights,
                    triu, im, cm, (rs["se_intra"], rs["se_cross"]), r_lev,
                    pre_indices=coh.pre_indices, baseline_difference=True,
                    override_redistr_vals=(float(p_i[s]), float(p_c[s])) if p_i is not None else None,
                )
                for s in range(ns)
            ], axis=0)
            q_sv = sv @ U_pool[sl, :]
            q_c = q_sv - q_sv.mean(axis=0, keepdims=True)
            v_proj_subj_sem += float(np.sum(q_c**2) / (ns * (ns - 1) * d_pool))
        v_proj = max(v_proj_subj_sem, 1.0e-4)

        diff_g = G_mat - q_obs_vec[None, :]
        rss_grid = np.sum(diff_g * diff_g, axis=1)

        def _pred_q(eta: float, alpha: float, gamma: float) -> np.ndarray:
            pt = np.array([[eta, alpha, gamma]], dtype=np.float64)
            parts = []
            for i in range(n_c):
                sc, cw = scales_l[i], cohs[i].channel_weights
                r_se = (max(red_l[i]["se_intra"], 1e-6), max(red_l[i]["se_cross"], 1e-6))
                for blk in models[i]["blocks"]:
                    ci_b = blk["channel_idx"]
                    parts.append(blk["interp"](pt)[0] * (cw[ci_b] / sc[ci_b]))
                rv = np.maximum(models[i]["red_interp"](pt)[0], 0.0)
                parts.append(np.array([r_lev * cw[3] * rv[0] / r_se[0], r_lev * cw[3] * rv[1] / r_se[1]]))
            return np.concatenate(parts)

        def _refine(mask: np.ndarray, free_idx: tuple[int, ...]) -> tuple[float, np.ndarray]:
            cand_idx = np.flatnonzero(mask)
            best_g = cand_idx[int(np.argmin(rss_grid[cand_idx]))]
            best_rss = float(rss_grid[best_g])
            best_pt = grid_pts_3d[best_g].copy()
            bnds = [(0.0, 4.0), (0.0, 12.0), (0.0, 4.0)]
            sub_bnds = [bnds[j] for j in free_idx]

            def obj(x: np.ndarray) -> float:
                pt = np.zeros(3, dtype=np.float64)
                for val, j in zip(x, free_idx):
                    pt[j] = float(np.clip(val, bnds[j][0], bnds[j][1]))
                r = _pred_q(pt[0], pt[1], pt[2]) - q_obs_vec
                return float(np.dot(r, r))

            top_cands = cand_idx[np.argsort(rss_grid[cand_idx])[:2]]
            for ci0 in top_cands:
                x0 = np.array([grid_pts_3d[ci0, j] for j in free_idx], dtype=np.float64)
                res = minimize(obj, x0, method="Powell", bounds=sub_bnds, options={"xtol": 1e-3, "ftol": 1e-4, "maxiter": 60})
                if float(res.fun) < best_rss:
                    best_rss = float(res.fun)
                    best_pt = np.zeros(3, dtype=np.float64)
                    for val, j in zip(res.x, free_idx):
                        best_pt[j] = float(np.clip(val, bnds[j][0], bnds[j][1]))
            return best_rss, best_pt

        r1, _ = _refine(m1_mask, (2,))
        r2, _ = _refine(m2_mask, (0, 2))
        r2 = min(r2, r1)
        r3, p3 = _refine(np.ones(n_grid, dtype=bool), (0, 1, 2))
        r3 = min(r3, r2)

        return {
            "perm_idx": perm_idx,
            "v_proj": round(v_proj, 4),
            "M1_dchi2": round(max(0.0, (rss_q_null - r1) / v_proj), 4),
            "M2_dchi2": round(max(0.0, (rss_q_null - r2) / v_proj), 4),
            "M3_dchi2": round(max(0.0, (rss_q_null - r3) / v_proj), 4),
            "M3_exact_grid_dchi2": round(max(0.0, (rss_q_null - float(np.min(rss_grid))) / v_proj), 4),
            "M3_params": {"eta": round(float(p3[0]), 5), "alpha": round(float(p3[1]), 5), "gamma": round(float(p3[2]), 5)},
        }

    obs_res = _fit_one(-1)
    perm_res = []
    for p_idx in range(n_perm):
        perm_res.append(_fit_one(p_idx))
        if (p_idx + 1) % 50 == 0 or (p_idx + 1) == n_perm:
            print(f"  [Perm | {suite_name}] {p_idx + 1}/{n_perm} fitted ({time.perf_counter() - t0:.1f}s)", flush=True)

    top10 = sorted(perm_res, key=lambda r: r["M3_dchi2"], reverse=True)[:10]
    cert_tasks = [(-1, obs_res["M3_params"])] + [(r["perm_idx"], r["M3_params"]) for r in top10]
    cert_exact_raw: dict[int, Any] = {}
    with ProcessPoolExecutor(max_workers=min(len(cert_tasks), workers), initializer=_init_grid_worker) as ex:
        futs = [
            ex.submit(_grid_point_worker, (pid, {"eta": pm["eta"], "alpha": pm["alpha"], "beta": 0.0, "gamma": pm["gamma"], "rho": 0.5, "lam_act": 0.0}))
            for pid, pm in cert_tasks
        ]
        for fut in as_completed(futs):
            pid, raw_11 = fut.result()
            cert_exact_raw[pid] = raw_11[:n_c]

    def _exact_dchi2_for_perm(pid: int) -> float:
        if pid < 0:
            cohs_p = cohs
        else:
            rng = np.random.default_rng(20260404 + pid * 1009)
            signs = rng.choice([-1.0, 1.0], size=len(unique_clusters))
            cohs_p = _apply_sign_flips(cohs, frz_list, ckeys_list, {k: float(s) for k, s in zip(unique_clusters, signs)})
        y_parts, f_parts = [], []
        for i, coh in enumerate(cohs_p):
            frz = frz_list[i]
            im, cm = masks_list[i]
            sc, _ = calibrate_v8_cohort_channel_scales(coh, frz, triu, single_baseline_alff_floor=0.05)
            rs = compute_unbiased_redistribution_stats(coh.fc0_obs, coh.subject_fc0_obs, frz.FC0, coh.eval_indices, coh.pre_indices, triu, im, cm, True)
            yc = _extract_v8_delta_vector(
                coh.fc0_obs, coh.alff_obs, coh.fc_lag_asym_obs, frz.FC0, frz.ALFF, frz.FC_lag_asym,
                coh.eval_indices, sc, coh.channel_weights, triu, im, cm,
                (rs["se_intra"], rs["se_cross"]), r_lev, pre_indices=coh.pre_indices,
                baseline_difference=True, override_redistr_vals=(rs["unbiased_var_intra"], rs["unbiased_var_cross"]),
            )
            blks_m, red_m = cert_exact_raw[pid][i]
            fc = _whiten_blocks_full(blks_m, red_m, sc, coh.channel_weights, (rs["se_intra"], rs["se_cross"]), r_lev)
            y_parts.append(yc); f_parts.append(fc)
        y_v, f_v = np.concatenate(y_parts), np.concatenate(f_parts)
        vp = obs_res["v_proj"] if pid < 0 else perm_res[pid]["v_proj"]
        return round(float(max(0.0, (np.dot(y_v, y_v) - np.dot(y_v - f_v, y_v - f_v)) / vp)), 4)

    obs_exact_dchi2 = _exact_dchi2_for_perm(-1)
    top10_cert = []
    for r in top10:
        ex_v = _exact_dchi2_for_perm(r["perm_idx"])
        top10_cert.append({
            "perm_idx": r["perm_idx"],
            "linear_M3_dchi2": r["M3_dchi2"],
            "exact_grid_M3_dchi2": r["M3_exact_grid_dchi2"],
            "exact_ode_M3_dchi2": ex_v,
            "abs_diff": round(abs(ex_v - r["M3_dchi2"]), 4),
        })

    e3 = json.loads(Path("results/v8/e3/v8_e3_joint_inversion_report.json").read_text(encoding="utf-8"))
    locked_obs = float(e3[f"{suite_name}_nested_inversion"]["models"]["M3_STC_Core"]["delta_chi2_vs_null"])
    m3_null = np.array([r["M3_dchi2"] for r in perm_res], dtype=np.float64)
    m3_grid_null = np.array([r["M3_exact_grid_dchi2"] for r in perm_res], dtype=np.float64)
    m2_null = np.array([r["M2_dchi2"] for r in perm_res], dtype=np.float64)
    m1_null = np.array([r["M1_dchi2"] for r in perm_res], dtype=np.float64)
    emp_p = float((int(np.sum(m3_null >= locked_obs)) + 1) / (n_perm + 1))

    return {
        "suite": suite_name,
        "n_perm": n_perm,
        "n_unique_subject_clusters": len(unique_clusters),
        "n_cohort_subject_rows": sum(len(kl) for kl in ckeys_list),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "unpermuted_observed_check": {
            "locked_v8_e3_M3_dchi2": round(locked_obs, 4),
            "linear_manifold_M3_dchi2": obs_res["M3_dchi2"],
            "exact_ode_at_manifold_opt_M3_dchi2": obs_exact_dchi2,
            "v_proj": obs_res["v_proj"],
            "M1_dchi2": obs_res["M1_dchi2"],
            "M2_dchi2": obs_res["M2_dchi2"],
            "M3_params": obs_res["M3_params"],
        },
        "top10_exact_ode_certification": {
            "max_abs_diff_dchi2": round(max(x["abs_diff"] for x in top10_cert), 4),
            "exact_ode_max_null_dchi2": round(max(x["exact_ode_M3_dchi2"] for x in top10_cert), 4),
            "rows": top10_cert,
        },
        "M3_null_distribution": {
            "mean": round(float(np.mean(m3_null)), 4),
            "std": round(float(np.std(m3_null, ddof=1)), 4),
            "median": round(float(np.median(m3_null)), 4),
            "q90": round(float(np.percentile(m3_null, 90)), 4),
            "q95": round(float(np.percentile(m3_null, 95)), 4),
            "q99": round(float(np.percentile(m3_null, 99)), 4),
            "max": round(float(np.max(m3_null)), 4),
            "exact_grid_q95": round(float(np.percentile(m3_grid_null, 95)), 4),
            "exact_grid_q99": round(float(np.percentile(m3_grid_null, 99)), 4),
            "exact_grid_max": round(float(np.max(m3_grid_null)), 4),
            "n_exceeding_obs": int(np.sum(m3_null >= locked_obs)),
            "empirical_p_value": round(emp_p, 5),
        },
        "M2_null_summary": {
            "mean": round(float(np.mean(m2_null)), 4),
            "q95": round(float(np.percentile(m2_null, 95)), 4),
            "q99": round(float(np.percentile(m2_null, 99)), 4),
            "max": round(float(np.max(m2_null)), 4),
            "empirical_p_value": round(float((int(np.sum(m2_null >= obs_res["M2_dchi2"])) + 1) / (n_perm + 1)), 5),
        },
        "M1_null_summary": {
            "mean": round(float(np.mean(m1_null)), 4),
            "q95": round(float(np.percentile(m1_null, 95)), 4),
            "max": round(float(np.max(m1_null)), 4),
        },
        "M3_null_samples": [round(float(x), 4) for x in m3_null.tolist()],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=250)
    ap.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 4))
    args = ap.parse_args()

    t0 = time.perf_counter()
    ebic_tables = compute_exact_ebic_tables()
    atlas = VolumetricSchaefer200Atlas()
    cohs_11 = build_v8_joint11_cohorts("linresp", atlas)
    op = V8TwoStageSTCOperator(PREREG_V8_OP_CFG, max_doubling_iters=24, tol=1.0e-10)
    p_null = V8Parameters(eta=0.0, alpha=0.0, beta=0.0, gamma=0.0, rho=0.5, lam_act=0.0)
    triu = np.triu_indices(200, k=1)
    frz_11, msk_11 = [], []
    for c in cohs_11:
        cl = max(max(c.eval_indices), max(c.pre_indices)) + 1
        es = set(c.pre_indices) | set(c.eval_indices)
        frz_11.append(op.rollout(c.baseline, c.segments[: cl - 1], p_null, obs_u_ext=None if c.obs_u_ext is None else c.obs_u_ext[:cl], sample_tr_sec=c.tr_sec, lag_readout_indices=es))
        msk_11.append(_circuit_edge_masks(200, triu, c.get_active_nodes()))

    manifold = _build_linear_manifold(cohs_11, args.workers)
    j7_res = _run_suite_perms("joint7", cohs_11[:7], frz_11[:7], msk_11[:7], manifold["cohort_models"][:7], manifold["grid_pts_3d"], [b[:7] for b in manifold["basis_raw"]], args.n_perm, args.workers)
    j11_res = _run_suite_perms("joint11", cohs_11, frz_11, msk_11, manifold["cohort_models"], manifold["grid_pts_3d"], manifold["basis_raw"], args.n_perm, args.workers)

    report = {
        "audit": "Audit 4: Subject-Cluster Pre/Post Sign-Flip Permutation Null (N=250) & Exact EBIC Audit",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "manifold_verification": {
            "grid_shape": [len(ETA_GRID), len(ALP_GRID), len(GAM_GRID)],
            "interpolation_method": "full_rank_svd_convex_trilinear_zero_runge",
            "max_svd_rel_err": round(manifold["max_svd_rel_err"], 9),
            "grid_elapsed_sec": manifold["grid_elapsed_sec"],
        },
        "exact_ebic_comparison_tables8_9": ebic_tables,
        "joint7_permutation_null": j7_res,
        "joint11_permutation_null": j11_res,
    }
    out = Path("results/v8_audit/permutation_null_and_ebic.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Audit 4] Done in {report['elapsed_sec']}s -> {out}", flush=True)
    for nm, r in (("Joint-7", j7_res), ("Joint-11", j11_res)):
        nd = r["M3_null_distribution"]
        oc = r["unpermuted_observed_check"]
        tc = r["top10_exact_ode_certification"]
        print(
            f"  {nm:8s} (clusters={r['n_unique_subject_clusters']}/{r['n_cohort_subject_rows']} rows): "
            f"locked={oc['locked_v8_e3_M3_dchi2']:.2f} | opt_exact={oc['exact_ode_at_manifold_opt_M3_dchi2']:.2f} (lin={oc['linear_manifold_M3_dchi2']:.2f}) | "
            f"null mean={nd['mean']:.2f}, q95={nd['q95']:.2f}, q99={nd['q99']:.2f}, max={nd['max']:.2f} "
            f"(exact-ODE max={tc['exact_ode_max_null_dchi2']:.2f}, top10 max diff={tc['max_abs_diff_dchi2']:.4f}) | "
            f"emp p={nd['empirical_p_value']:.5f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
