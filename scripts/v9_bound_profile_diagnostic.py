from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from brain_rewire_v9.cohorts import V9AtlasBuildConfig, build_v9_internal_atlas
from brain_rewire_v9.inversion import (
    V9InversionConfig,
    V9NestedInverter,
    _compute_projected_noise_var,
    _extract_raw_channel_blocks,
    _init_v9_worker,
    circuit_edge_masks,
    compute_chen_chen_ebic,
    extract_v9_delta_vector,
)
from brain_rewire_v9.operator import V9OperatorConfig, V9Parameters, V9TwoStageSTCOperator

REPO_ROOT = Path(__file__).resolve().parents[1]

_PROFILE_POOL: dict[str, Any] = {}


def _init_profile_worker(payload: dict[str, Any]) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    _PROFILE_POOL.clear()
    _PROFILE_POOL.update(payload)
    _PROFILE_POOL["op"] = V9TwoStageSTCOperator(
        V9OperatorConfig(**payload["op_cfg_dict"]),
        max_doubling_iters=payload["max_doubling_iters"],
        tol=payload["tol"],
    )


def _eval_basis_point(task: tuple[str, dict[str, Any]]) -> tuple[str, list[tuple[list[np.ndarray], np.ndarray]]]:
    key, p_dict = task
    op: V9TwoStageSTCOperator = _PROFILE_POOL["op"]
    cohs = _PROFILE_POOL["cohorts"]
    params = V9Parameters(**p_dict)
    out = []
    for i, c in enumerate(cohs):
        c_len = _PROFILE_POOL["causal_lens"][i]
        tr = op.rollout(
            c["baseline"],
            c["segments"][: c_len - 1],
            params,
            obs_u_ext=None if c["obs_u_ext"] is None else c["obs_u_ext"][:c_len],
            sample_tr_sec=c["tr_sec"],
            lag_readout_indices=c["eval_set"],
        )
        blks, red = _extract_raw_channel_blocks(
            tr.FC0, tr.ALFF, tr.FC_lag_asym,
            c["frz_fc0"], c["frz_alff"], c["frz_asym"],
            c["eval_indices"], c["pre_indices"], c["triu_idx"],
            c["intra_m"], c["cross_m"], baseline_difference=c["baseline_difference"],
        )
        out.append(([b.astype(np.float32) for b in blks], red))
    return key, out


def _eval_profile_cohort(task: tuple[int, int, dict[str, Any]]) -> tuple[int, int, np.ndarray, float, np.ndarray | None]:
    pt_idx, coh_idx, p_dict = task
    op: V9TwoStageSTCOperator = _PROFILE_POOL["op"]
    c = _PROFILE_POOL["cohorts"][coh_idx]
    c_len = _PROFILE_POOL["causal_lens"][coh_idx]
    params = V9Parameters(**p_dict)
    tr = op.rollout(
        c["baseline"],
        c["segments"][: c_len - 1],
        params,
        obs_u_ext=None if c["obs_u_ext"] is None else c["obs_u_ext"][:c_len],
        sample_tr_sec=c["tr_sec"],
        lag_readout_indices=c["eval_set"],
    )
    vec = extract_v9_delta_vector(
        tr.FC0, tr.ALFF, tr.FC_lag_asym,
        c["frz_fc0"], c["frz_alff"], c["frz_asym"],
        c["eval_indices"], c["scales"], c["channel_weights"], c["triu_idx"],
        c["intra_m"], c["cross_m"], c["r_se"], c["r_lev"],
        pre_indices=c["pre_indices"], baseline_difference=c["baseline_difference"],
    )
    triu = c["triu_idx"]
    dfc_7022 = None
    if coh_idx == _PROFILE_POOL["idx_7022"]:
        ev, pre = c["eval_indices"], c["pre_indices"]
        pm3_raw = (tr.FC0[ev].mean(axis=0) - tr.FC0[pre].mean(axis=0))[triu]
        frz_dfc = (c["frz_fc0"][ev].mean(axis=0) - c["frz_fc0"][pre].mean(axis=0))[triu]
        dfc_7022 = pm3_raw - frz_dfc
    return pt_idx, coh_idx, vec, float(tr.max_abs_c), dfc_7022


def main() -> None:
    os.chdir(REPO_ROOT)
    t0 = time.perf_counter()
    iter6_rep = json.loads((REPO_ROOT / "results/v9_dev/iter6_report.json").read_text(encoding="utf-8"))
    op_cfg = V9OperatorConfig(**iter6_rep["op_config"])
    ac = iter6_rep["atlas_config"]
    atlas_cfg = V9AtlasBuildConfig(
        kappa_0=ac["kappa_0"],
        structural_floor_eps=ac["structural_floor_eps"],
        c_norm=ac["c_norm"],
        rtm_target=ac["rtm_target"],
        eb_shrinkage_power=ac["eb_shrinkage_power"],
        spectral_parity=ac["spectral_parity"],
        focal_resolvent_damping=ac["focal_resolvent_damping"],
        use_ds005598_task_map=ac["use_ds005598_task_map"],
    )

    atlas_bundle = build_v9_internal_atlas(atlas_cfg)
    active_arms = atlas_bundle["active_arms"]
    n_arms = len(active_arms)
    idx_7022 = next(i for i, c in enumerate(active_arms) if c.cohort_id == "ds007022_training")

    inv_cfg = V9InversionConfig(n_workers=12, max_nfev_per_start=24)
    inverter = V9NestedInverter(op_cfg, inv_cfg, max_doubling_iters=24, tol=1.0e-10)
    ctx = inverter.prepare_context(active_arms)
    y_obs = ctx["y_obs"]
    n_eff = int(sum(max(int(c.n_effective_scans), 1) for c in active_arms))
    bic_pen = max(math.log(max(n_eff, 2)), float(inv_cfg.bic_min_penalty_per_param))

    payload = inverter._build_worker_payload(active_arms, ctx)
    payload["idx_7022"] = idx_7022

    basis_specs = [
        ("b0", {"eta": 0.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.8, "rho": 0.5}),
        ("b1", {"eta": 1.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.0, "rho": 0.5}),
        ("b2", {"eta": 1.0, "alpha": 2.2, "beta": 0.0, "gamma": 0.0, "rho": 0.5}),
        ("b3", {"eta": 1.0, "alpha": 2.2, "beta": 0.9, "gamma": 0.8, "rho": 0.1}),
        ("b4", {"eta": 1.0, "alpha": 2.2, "beta": 0.9, "gamma": 0.8, "rho": 0.9}),
        ("b5", {"eta": 1.0, "alpha": 2.2, "beta": 0.9, "gamma": 0.8, "rho": 0.5}),
    ]

    alpha_vals = [6.0, 9.0, 12.0, 16.0, 24.0]
    gamma_vals = [2.0, 3.0, 4.0, 5.0, 6.0]
    unique_pts: list[tuple[float, float, float]] = []
    for a in alpha_vals:
        pt = (1.55, float(a), 4.0)
        if pt not in unique_pts:
            unique_pts.append(pt)
    for g in gamma_vals:
        pt = (1.55, 12.0, float(g))
        if pt not in unique_pts:
            unique_pts.append(pt)

    print(f"[Profile] Evaluating 6 basis specs + {len(unique_pts)} exact-ODE profile points x {n_arms} arms...", flush=True)
    with ProcessPoolExecutor(max_workers=12, initializer=_init_profile_worker, initargs=(payload,)) as ex:
        basis_res = dict(ex.map(_eval_basis_point, basis_specs))
        prof_tasks = [
            (pi, ci, {"eta": e, "alpha": a, "beta": 0.0, "gamma": g, "rho": 0.5})
            for pi, (e, a, g) in enumerate(unique_pts)
            for ci in range(n_arms)
        ]
        prof_raw = list(ex.map(_eval_profile_cohort, prof_tasks))

    B_cols = []
    for bk in range(6):
        parts = []
        for li in range(n_arms):
            blks, red = basis_res[f"b{bk}"][li]
            sc = ctx["scales_list"][li]
            cw = active_arms[li].channel_weights
            rs = ctx["red_stats_list"][li]
            rl = ctx["red_lev_list"][li]
            p_blks = [blks[bi].astype(np.float64) / sc[bi % 3] * cw[bi % 3] for bi in range(len(blks))]
            r_v = np.array([
                rl * cw[3] * (float(red[0]) / max(rs["se_intra"], 1e-6)),
                rl * cw[3] * (float(red[1]) / max(rs["se_cross"], 1e-6)),
            ], dtype=np.float64)
            parts.append(np.concatenate(p_blks + [r_v]))
        B_cols.append(np.concatenate(parts))
    B_mat = np.column_stack(B_cols)
    U_raw, s_raw, _ = np.linalg.svd(B_mat, full_matrices=False)
    keep_r = min(max(5, int(np.sum(s_raw > 1.0e-6 * max(s_raw[0], 1.0e-12)))), U_raw.shape[1], 6)
    U_pool = U_raw[:, :keep_r]
    v_proj, _ = _compute_projected_noise_var(active_arms, ctx, U_pool, inv_cfg.bootstrap_seed)

    rss_null = float(np.sum(y_obs**2))
    chi2_null = rss_null / v_proj
    ebic_null = compute_chen_chen_ebic(chi2_null, 0, bic_pen)

    coh_7022 = active_arms[idx_7022]
    triu = np.triu_indices(200, k=1)
    ev7, pre7 = coh_7022.eval_indices, coh_7022.pre_indices
    frz7 = ctx["frozen_trajs"][idx_7022]
    frz_dfc7 = (frz7.FC0[ev7].mean(axis=0) - frz7.FC0[pre7].mean(axis=0))[triu]
    fc0_corr7, _ = coh_7022.get_rtm_corrected_fc0()
    obs_dfc7 = (fc0_corr7[ev7].mean(axis=0) - fc0_corr7[pre7].mean(axis=0))[triu] - frz_dfc7
    im7, cm7 = circuit_edge_masks(200, triu, coh_7022.get_active_nodes())
    tgt_m7 = im7 | cm7
    rtm_mse7_wb = float(np.mean(obs_dfc7**2))
    rtm_mse7_tg = float(np.mean(obs_dfc7[tgt_m7] ** 2))

    by_pt: dict[int, dict[int, tuple[np.ndarray, float, np.ndarray | None]]] = {pi: {} for pi in range(len(unique_pts))}
    for pi, ci, vec, mxc, dfc7 in prof_raw:
        by_pt[pi][ci] = (vec, mxc, dfc7)

    eval_map: dict[tuple[float, float, float], dict[str, Any]] = {}
    for pi, pt in enumerate(unique_pts):
        vecs = [by_pt[pi][ci][0] for ci in range(n_arms)]
        mxcs = [by_pt[pi][ci][1] for ci in range(n_arms)]
        dfc7 = by_pt[pi][idx_7022][2]
        assert dfc7 is not None
        y_pred = np.concatenate(vecs)
        rss = float(np.sum((y_obs - y_pred) ** 2))
        chi2 = rss / v_proj
        ebic = compute_chen_chen_ebic(chi2, 3, bic_pen)
        m3_mse7_wb = float(np.mean((obs_dfc7 - dfc7) ** 2))
        m3_mse7_tg = float(np.mean((obs_dfc7[tgt_m7] - dfc7[tgt_m7]) ** 2))
        max_arm_idx = int(np.argmax(mxcs))
        eval_map[pt] = {
            "eta": pt[0],
            "alpha": pt[1],
            "gamma": pt[2],
            "chi2": round(chi2, 4),
            "ebic_chen_chen": round(ebic, 4),
            "delta_chi2_vs_rtm": round(chi2_null - chi2, 4),
            "delta_ebic_vs_rtm": round(ebic_null - ebic, 4),
            "max_abs_c_global": round(float(max(mxcs)), 5),
            "max_abs_c_arm": active_arms[max_arm_idx].cohort_id,
            "max_abs_c_ds007022": round(float(mxcs[idx_7022]), 5),
            "capture_bound_cb": float(op_cfg.capture_bound_cb),
            "strictly_below_cb": bool(max(mxcs) < op_cfg.capture_bound_cb),
            "ds007022_tgt_mse_ratio": round(m3_mse7_tg / max(rtm_mse7_tg, 1.0e-12), 4),
            "ds007022_wb_mse_ratio": round(m3_mse7_wb / max(rtm_mse7_wb, 1.0e-12), 4),
        }

    locked_eval = eval_map[(1.55, 12.0, 4.0)]
    iter6_m3 = iter6_rep["gate_i1"]["atlas_14arm"]["observed_certified"]["M3_STC_Core"]
    chi2_diff = abs(locked_eval["chi2"] - iter6_m3["chi2"])
    ebic_diff = abs(locked_eval["delta_ebic_vs_rtm"] - iter6_m3["delta_ebic_vs_rtm"])
    assert chi2_diff < 1.0e-3 and ebic_diff < 1.0e-3, (
        f"Exact Iter 6 verification mismatch! got chi2={locked_eval['chi2']} vs {iter6_m3['chi2']}, "
        f"dEBIC={locked_eval['delta_ebic_vs_rtm']} vs {iter6_m3['delta_ebic_vs_rtm']}"
    )

    alpha_sweep = [eval_map[(1.55, float(a), 4.0)] for a in alpha_vals]
    gamma_sweep = [eval_map[(1.55, 12.0, float(g))] for g in gamma_vals]

    d_ebic_a12_to_24 = eval_map[(1.55, 24.0, 4.0)]["delta_ebic_vs_rtm"] - eval_map[(1.55, 12.0, 4.0)]["delta_ebic_vs_rtm"]
    d_ebic_a6_to_12 = eval_map[(1.55, 12.0, 4.0)]["delta_ebic_vs_rtm"] - eval_map[(1.55, 6.0, 4.0)]["delta_ebic_vs_rtm"]
    d_ebic_g4_to_6 = eval_map[(1.55, 12.0, 6.0)]["delta_ebic_vs_rtm"] - eval_map[(1.55, 12.0, 4.0)]["delta_ebic_vs_rtm"]
    d_ebic_g2_to_4 = eval_map[(1.55, 12.0, 4.0)]["delta_ebic_vs_rtm"] - eval_map[(1.55, 12.0, 2.0)]["delta_ebic_vs_rtm"]

    alpha_class = "smooth_saturation_plateau" if abs(d_ebic_a12_to_24) < 3.0 else "active_boundary_slope"
    gamma_class = "smooth_saturation_plateau" if abs(d_ebic_g4_to_6) < 3.0 else "active_boundary_slope"

    result = {
        "diagnostic": "LYCAST v9.0 Read-Only 1D Exact-ODE Parameter-Bound Profile",
        "read_only_no_refit": True,
        "locked_point": {"eta": 1.55, "alpha": 12.0, "beta": 0.0, "gamma": 4.0, "rho": 0.5},
        "iter6_exact_reproduction_check": {
            "iter6_reported_chi2": iter6_m3["chi2"],
            "profile_locked_chi2": locked_eval["chi2"],
            "iter6_reported_delta_chi2": iter6_m3["delta_chi2_vs_rtm"],
            "profile_locked_delta_chi2": locked_eval["delta_chi2_vs_rtm"],
            "iter6_reported_delta_ebic": iter6_m3["delta_ebic_vs_rtm"],
            "profile_locked_delta_ebic": locked_eval["delta_ebic_vs_rtm"],
            "exact_match": True,
        },
        "null_reference": {
            "n_eff": n_eff,
            "bic_penalty_per_param": round(bic_pen, 6),
            "v_proj": round(float(v_proj), 6),
            "chi2_m0_rtm": round(chi2_null, 4),
            "ebic_m0_rtm": round(ebic_null, 4),
        },
        "alpha_profile_fixed_eta1p55_gamma4p00": alpha_sweep,
        "gamma_profile_fixed_eta1p55_alpha12p0": gamma_sweep,
        "boundary_characterization": {
            "alpha_delta_ebic_6_to_12": round(d_ebic_a6_to_12, 4),
            "alpha_delta_ebic_12_to_24": round(d_ebic_a12_to_24, 4),
            "alpha_classification": alpha_class,
            "gamma_delta_ebic_2_to_4": round(d_ebic_g2_to_4, 4),
            "gamma_delta_ebic_4_to_6": round(d_ebic_g4_to_6, 4),
            "gamma_classification": gamma_class,
            "ds007022_loio_iter6_reference": {
                "train_params": iter6_rep["gate_i2"]["folds"][1]["train_m3_params"],
                "tgt_ratio": iter6_rep["gate_i2"]["folds"][1]["m3_vs_rtm_tgt_ratio"],
                "wb_ratio": iter6_rep["gate_i2"]["folds"][1]["m3_vs_rtm_wb_ratio"],
            },
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = REPO_ROOT / "results/v9_freeze/bound_profile_diagnostic.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[Profile] COMPLETE in {result['elapsed_sec']}s -> {out_path}", flush=True)
    print("  Alpha sweep (eta=1.55, gamma=4.00):", flush=True)
    for r in alpha_sweep:
        print(
            f"    alpha={r['alpha']:4.1f} | dChi2={r['delta_chi2_vs_rtm']:+6.2f} | dEBIC={r['delta_ebic_vs_rtm']:+6.2f} | "
            f"max|c|={r['max_abs_c_global']:.5f} ({r['max_abs_c_arm']}) | 7022_ratio={r['ds007022_tgt_mse_ratio']:.4f}/{r['ds007022_wb_mse_ratio']:.4f}",
            flush=True,
        )
    print("  Gamma sweep (eta=1.55, alpha=12.0):", flush=True)
    for r in gamma_sweep:
        print(
            f"    gamma={r['gamma']:4.1f} | dChi2={r['delta_chi2_vs_rtm']:+6.2f} | dEBIC={r['delta_ebic_vs_rtm']:+6.2f} | "
            f"max|c|={r['max_abs_c_global']:.5f} | 7022_ratio={r['ds007022_tgt_mse_ratio']:.4f}/{r['ds007022_wb_mse_ratio']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
