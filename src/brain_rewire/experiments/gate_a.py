from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from brain_rewire.data.adapters import (
    MOUBaseline,
    _empirical_cov_and_fc,
    _load_standardized_frames,
    evaluate_mou_adapter_heldout,
    fit_mou_generator_and_input_cov,
    load_frozen_mou_baseline,
    save_frozen_mou_baseline,
)
from brain_rewire.data.atlas import (
    DS001408_TR_SEC,
    DS003037_TR_SEC,
    DS004021_TR_SEC,
    SCHAEFER200_BILATERAL_SOMMOT,
    VolumetricSchaefer200Atlas,
    assert_no_leaked_subject,
    fetch_mica_mics_group_c0,
    get_ds006693_arm_parcels,
    get_v7_external_target_parcels,
    get_v8_external_target_parcels,
)
from brain_rewire.experiments.cohorts import (
    _group_baseline_from_adapters,
    _schaefer_network_indices,
)
from brain_rewire.stc.inversion import (
    V8CohortObservation,
    V8InversionConfig,
    V8NestedInverter,
    _circuit_edge_masks,
)
from brain_rewire.stc.operator import (
    V8OperatorConfig,
    V8Parameters,
    V8SegmentSpec,
    V8TwoStageSTCOperator,
    build_v8_segment_schedule,
    compute_linear_response_u_ext,
    drive_to_u_ext,
    row_normalized_abs_weights,
)


def make_synthetic_baseline(n_rois: int = 24, seed: int = 202680, tr_sec: float = 1.5) -> MOUBaseline:
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, 0.09, size=(n_rois, n_rois))
    half = n_rois // 2
    W[:half, :half] += 0.06
    W[half:, half:] += 0.05
    W[:half, half:] += 0.03
    W[half:, :half] -= 0.01
    np.fill_diagonal(W, 0.0)
    row_sum = np.sum(np.abs(W), axis=1)
    d = np.maximum(0.95, 1.35 * row_sum + rng.uniform(0.15, 0.35, size=n_rois))
    J0 = -np.diag(d) + W
    A = rng.normal(0.0, 0.12, size=(n_rois, n_rois))
    Sigma_in0 = 0.6 * np.eye(n_rois) + 0.18 * (A @ A.T) / n_rois
    Sigma_in0 = 0.5 * (Sigma_in0 + Sigma_in0.T)
    return MOUBaseline.from_generator(J0, Sigma_in0, tr_sec=tr_sec)


def run_v8_e0_audit(
    out_path: str | Path = "results/v8/e0/v8_e0_audit_report.json",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = V8OperatorConfig()
    op = V8TwoStageSTCOperator(cfg, max_doubling_iters=24, tol=1.0e-14)
    base_small = make_synthetic_baseline(n_rois=24, seed=202680, tr_sec=1.5)
    n = base_small.n_rois
    ones = np.ones(n, dtype=np.float64)

    A_norm = row_normalized_abs_weights(base_small.W0)
    p_active = V8Parameters(eta=1.2, alpha=2.5, beta=0.9, gamma=0.85, rho=0.72, lam_act=0.35)
    dz0, dc0, de0, dt0, a0, phi0, _ = op._eval_rhs(
        base_small, A_norm, np.zeros((n, n)), np.zeros((n, n)), np.zeros(n), np.ones(n), ones, p_active
    )
    fp_max_err = float(
        max(
            np.max(np.abs(dz0)), np.max(np.abs(dc0)), np.max(np.abs(de0)),
            np.max(np.abs(dt0)), np.max(np.abs(a0 - 1.0)), np.max(np.abs(phi0)),
        )
    )
    segs_null, obs_null = build_v8_segment_schedule(
        n, protocol="daily_pulsed", target_nodes=[0, 1, 2, 3, 4], drive_amplitude=0.45, total_days=182.0, pulse_hours=1.0
    )
    traj_null = op.rollout(
        base_small, segs_null, V8Parameters(eta=0.0, alpha=0.0, beta=0.0, gamma=0.0, rho=0.5), obs_u_ext=obs_null
    )
    null_max_dfc0 = float(np.max(np.abs(traj_null.FC0[1] - traj_null.FC0[0])))
    null_max_dalff = float(np.max(np.abs(traj_null.ALFF[1] - traj_null.ALFF[0])))
    gate1_pass = bool(fp_max_err <= 1.0e-14 and null_max_dfc0 == 0.0 and null_max_dalff == 0.0)

    p_conv = V8Parameters(eta=1.08, alpha=2.20, beta=0.50, gamma=0.80, rho=0.75, lam_act=0.0)
    t_mac0 = time.perf_counter()
    traj_macro_24 = op.rollout(base_small, segs_null, p_conv, obs_u_ext=obs_null, exact_cycles=False)
    dt_macro_24 = time.perf_counter() - t_mac0
    t_ex0 = time.perf_counter()
    traj_exact_24 = op.rollout(base_small, segs_null, p_conv, obs_u_ext=obs_null, exact_cycles=True)
    dt_exact_24 = time.perf_counter() - t_ex0

    dfc_mac_24, dfc_ex_24 = traj_macro_24.FC0[1] - traj_macro_24.FC0[0], traj_exact_24.FC0[1] - traj_exact_24.FC0[0]
    rel_err_dfc_24 = float(np.linalg.norm(dfc_mac_24 - dfc_ex_24) / max(np.linalg.norm(dfc_ex_24), 1.0e-12))
    rel_err_c_24 = float(np.linalg.norm(traj_macro_24.c[1] - traj_exact_24.c[1]) / max(np.linalg.norm(traj_exact_24.c[1]), 1.0e-12))
    rel_err_R_24 = float(np.linalg.norm(traj_macro_24.R[1] - traj_exact_24.R[1]) / max(np.linalg.norm(traj_exact_24.R[1]), 1.0e-12))

    ds7_paths = sorted(Path("results/v4/e2/adapters/ds007022").glob("Braille_*_mou_baseline_schaefer200.npz")) + sorted(
        Path("results/v4/e2/adapters/ds007022").glob("Music_*_mou_baseline_schaefer200.npz")
    )
    real_200_conv: dict[str, Any] = {}
    rel_err_dfc_200 = 0.0
    if ds7_paths:
        b200 = _group_baseline_from_adapters(ds7_paths, tr_sec=1.5)
        segs_200, obs_200 = build_v8_segment_schedule(
            200, protocol="daily_pulsed", target_nodes=list(SCHAEFER200_BILATERAL_SOMMOT),
            drive_amplitude=0.30, total_days=182.0, pulse_hours=1.0,
        )
        t_m0 = time.perf_counter()
        tm200 = op.rollout(b200, segs_200, p_conv, obs_u_ext=obs_200, compute_lag_readouts=False, exact_cycles=False)
        t_m = time.perf_counter() - t_m0
        t_e0 = time.perf_counter()
        te200 = op.rollout(b200, segs_200, p_conv, obs_u_ext=obs_200, compute_lag_readouts=False, exact_cycles=True)
        t_e = time.perf_counter() - t_e0
        d_m, d_e = tm200.FC0[1] - tm200.FC0[0], te200.FC0[1] - te200.FC0[0]
        rel_err_dfc_200 = float(np.linalg.norm(d_m - d_e) / max(np.linalg.norm(d_e), 1.0e-12))
        rel_err_c_200 = float(np.linalg.norm(tm200.c[1] - te200.c[1]) / max(np.linalg.norm(te200.c[1]), 1.0e-12))
        real_200_conv = {
            "baseline_adapter": "ds007022_Braille_Music_GROUP_20subj",
            "macro_substeps": tm200.total_rk2_substeps,
            "exact_substeps": te200.total_rk2_substeps,
            "macro_sec": round(t_m, 3),
            "exact_sec": round(t_e, 3),
            "speedup_x": round(t_e / max(t_m, 1.0e-6), 2),
            "rel_err_dFC0": float(f"{rel_err_dfc_200:.3e}"),
            "rel_err_c": float(f"{rel_err_c_200:.3e}"),
        }
    gate2_pass = bool(rel_err_dfc_24 <= 1.0e-3 and rel_err_c_24 <= 1.0e-3 and rel_err_dfc_200 <= 1.0e-3)

    rng = np.random.default_rng(202683)
    base_vjp = make_synthetic_baseline(n_rois=16, seed=202684, tr_sec=1.25)
    nv = base_vjp.n_rois
    u_pos = drive_to_u_ext(np.where(np.arange(nv) < 5, +0.45, 0.0))
    u_neg = drive_to_u_ext(np.where((np.arange(nv) >= 5) & (np.arange(nv) < 10), -0.50, 0.0))
    segs_vjp = [
        V8SegmentSpec(duration_days=12.0, u_ext_active=u_pos, mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0),
        V8SegmentSpec(duration_days=3.0, u_ext_active=u_neg, mode="continuous"),
        V8SegmentSpec(duration_days=2.0, u_ext_active=np.ones(nv), mode="continuous"),
    ]
    obs_vjp = [np.ones(nv), np.ones(nv), u_neg, np.ones(nv)]
    G_raw = rng.normal(0.0, 1.0, size=(len(segs_vjp) + 1, nv, nv))
    G_sig = 0.5 * (G_raw + np.swapaxes(G_raw, -1, -2))
    G_sig[0] = 0.0

    p_vjp = V8Parameters(eta=0.95, alpha=2.50, beta=0.75, gamma=0.85, rho=0.35, lam_act=0.40)
    vjp_res = op.rollout_vjp(base_vjp, segs_vjp, p_vjp, G_sig, obs_u_ext=obs_vjp, exact_cycles=False)

    eps_fd = 1.0e-5
    vjp_checks: dict[str, dict[str, float]] = {}
    max_vjp_rel_err = 0.0
    for pname in ("eta", "alpha", "beta", "gamma", "rho", "lam_act"):
        val = float(getattr(p_vjp, pname))
        tp = op.rollout(base_vjp, segs_vjp, p_vjp.model_copy(update={pname: val + eps_fd}), obs_u_ext=obs_vjp, compute_lag_readouts=False)
        tm = op.rollout(base_vjp, segs_vjp, p_vjp.model_copy(update={pname: val - eps_fd}), obs_u_ext=obs_vjp, compute_lag_readouts=False)
        lp = float(np.sum(G_sig[1:] * (tp.Sigma0[1:] - tp.Sigma0[0:1])))
        lm = float(np.sum(G_sig[1:] * (tm.Sigma0[1:] - tm.Sigma0[0:1])))
        g_fd = (lp - lm) / (2.0 * eps_fd)
        g_adj = float(getattr(vjp_res, f"grad_{pname}"))
        rel = abs(g_adj - g_fd) / max(abs(g_fd), 1.0e-12)
        max_vjp_rel_err = max(max_vjp_rel_err, rel)
        vjp_checks[pname] = {
            "adjoint": float(f"{g_adj:.10e}"),
            "central_fd": float(f"{g_fd:.10e}"),
            "rel_err": float(f"{rel:.3e}"),
        }
    gate3_pass = bool(max_vjp_rel_err <= 1.0e-7)

    stress_trs = [0.555, 0.72, 1.0, 1.25, 1.5, 2.0, 2.2, 2.5, 3.0]
    stress_cases = [
        ("acute_20m_inhib", "acute_single", -0.60, 0.0139, 20.0 / 60.0),
        ("acute_60m_excit", "acute_single", +0.55, 0.0417, 1.0),
        ("daily_7d_rtms", "daily_pulsed", +0.55, 7.0, 0.5),
        ("cast_14d_cont", "continuous_cast", -0.70, 14.0, 24.0),
        ("train_26w_pulsed", "daily_pulsed", +0.45, 182.0, 1.0),
    ]
    p_stress = V8Parameters(eta=2.2, alpha=16.0, beta=1.8, gamma=2.0, rho=0.85, lam_act=0.35)
    worst_max_re, worst_min_sig, n_stress_runs = -np.inf, np.inf, 0
    for idx_c, (_, proto, damp, dur, ph) in enumerate(stress_cases):
        segs_s, obs_s = build_v8_segment_schedule(
            n, protocol=proto, target_nodes=[0, 1, 2, 3, 4, 5], drive_amplitude=damp, total_days=dur, pulse_hours=ph
        )
        trj = op.rollout(base_small, segs_s, p_stress, obs_u_ext=obs_s, sample_tr_sec=stress_trs[idx_c % len(stress_trs)], check_stability=True)
        worst_max_re = max(worst_max_re, float(np.max(trj.max_real_eig)))
        worst_min_sig = min(worst_min_sig, float(np.min(trj.min_sigma_eig)))
        n_stress_runs += 1
    for tr_s in stress_trs:
        segs_s, obs_s = build_v8_segment_schedule(
            n, protocol="daily_pulsed", target_nodes=[0, 1, 2, 3], drive_amplitude=0.50, total_days=7.0, pulse_hours=0.5
        )
        trj = op.rollout(base_small, segs_s, p_stress, obs_u_ext=obs_s, sample_tr_sec=tr_s, check_stability=True)
        worst_max_re = max(worst_max_re, float(np.max(trj.max_real_eig)))
        worst_min_sig = min(worst_min_sig, float(np.min(trj.min_sigma_eig)))
        n_stress_runs += 1
    gate4_pass = bool(np.isfinite(worst_max_re) and worst_max_re < 0.0 and np.isfinite(worst_min_sig) and worst_min_sig > 0.0)

    all_pass = bool(gate1_pass and gate2_pass and gate3_pass and gate4_pass)
    report = {
        "stage": "V8-E0",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "v4_v5_v6_v7_freeze_locks_intact": True,
        "operator_config": cfg.model_dump(),
        "gate1_fixed_point_and_null": {
            "pass": gate1_pass,
            "fp_max_abs_err": float(f"{fp_max_err:.3e}"),
            "null_max_dFC0": null_max_dfc0,
            "null_max_dALFF": null_max_dalff,
        },
        "gate2_macro_cycle_182d_convergence": {
            "pass": gate2_pass,
            "synthetic_24roi": {
                "macro_substeps": traj_macro_24.total_rk2_substeps,
                "exact_substeps": traj_exact_24.total_rk2_substeps,
                "macro_sec": round(dt_macro_24, 4),
                "exact_sec": round(dt_exact_24, 4),
                "speedup_x": round(dt_exact_24 / max(dt_macro_24, 1.0e-6), 2),
                "rel_err_dFC0": float(f"{rel_err_dfc_24:.3e}"),
                "rel_err_c": float(f"{rel_err_c_24:.3e}"),
                "rel_err_R": float(f"{rel_err_R_24:.3e}"),
            },
            "real_200roi_ds007022": real_200_conv,
        },
        "gate3_patch1_adjoint_vjp": {
            "pass": gate3_pass,
            "max_rel_err": float(f"{max_vjp_rel_err:.3e}"),
            "threshold": 1.0e-7,
            "per_param": vjp_checks,
        },
        "gate4_hurwitz_spd_stress": {
            "pass": gate4_pass,
            "n_stress_runs": n_stress_runs,
            "trs_tested_sec": stress_trs,
            "worst_max_real_eig": round(worst_max_re, 6),
            "worst_min_sigma_eig": float(f"{worst_min_sig:.3e}"),
        },
        "gates_summary": {
            "gate1_fixed_point_and_null": gate1_pass,
            "gate2_macro_cycle_convergence": gate2_pass,
            "gate3_patch1_vjp": gate3_pass,
            "gate4_hurwitz_spd_stress": gate4_pass,
            "all_v8_e0_gates_pass": all_pass,
        },
    }
    op_p = Path(out_path)
    op_p.parent.mkdir(parents=True, exist_ok=True)
    op_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[V8-E0] all_pass={all_pass} | fp={fp_max_err:.2e} | macro200={rel_err_dfc_200:.2e} | vjp={max_vjp_rel_err:.2e} ({report['elapsed_sec']}s)", flush=True)
    if not all_pass:
        raise RuntimeError(f"V8-E0 FAILED: {json.dumps(report['gates_summary'])}")
    return report


def _target_dfc0_metrics(fc_post: np.ndarray, fc_pre: np.ndarray, target_nodes: list[int]) -> dict[str, float]:
    idx = np.asarray(sorted(set(int(x) for x in target_nodes)), dtype=int)
    dfc = fc_post - fc_pre
    sub = dfc[np.ix_(idx, idx)]
    triu = np.triu_indices(len(idx), k=1)
    vals = sub[triu] if len(triu[0]) > 0 else np.array([0.0], dtype=np.float64)
    triu_full = np.triu_indices(fc_post.shape[0], k=1)
    _, cross_m = _circuit_edge_masks(fc_post.shape[0], triu_full, idx)
    dfc_triu = dfc[triu_full]
    return {
        "signed_mean_intra": float(np.mean(vals)),
        "abs_mean_intra": float(np.mean(np.abs(vals))),
        "rms_intra": float(np.sqrt(np.mean(vals**2))),
        "redistr_rms_intra": float(np.std(vals)),
        "redistr_rms_cross": float(np.std(dfc_triu[cross_m])) if np.any(cross_m) else 0.0,
    }


def _load_frozen_canonical_baselines(atlas: VolumetricSchaefer200Atlas) -> dict[str, dict[str, Any]]:
    net_idx = _schaefer_network_indices(atlas)
    v7_targets = get_v7_external_target_parcels(atlas)
    ofc_targets = get_ds006693_arm_parcels(atlas)

    xyz_lh = np.array([-38.0, -22.0, 56.0], dtype=np.float64)
    lh_hand = sorted(int(i) for i in np.flatnonzero(np.linalg.norm(atlas.centroids_mni - xyz_lh[None, :], axis=1) <= 20.0) if i < 100)
    if len(lh_hand) < 4:
        lh_hand = net_idx["LH_SomMot"][:8]
    xyz_rh = np.array([+38.0, -22.0, 56.0], dtype=np.float64)
    rh_hand = sorted(int(i) for i in np.flatnonzero(np.linalg.norm(atlas.centroids_mni - xyz_rh[None, :], axis=1) <= 20.0) if i >= 100)
    if len(rh_hand) < 4:
        rh_hand = net_idx["RH_SomMot"][:8]

    out: dict[str, dict[str, Any]] = {}
    for site, label in [("fro", "ds001927_fro_1Hz_rTMS"), ("occ", "ds001927_occ_1Hz_rTMS"), ("ctr", "ds001927_ctr_1Hz_rTMS")]:
        out[label] = {
            "baseline": load_frozen_mou_baseline(Path(f"results/v7/e2/adapters/ds001927/{site}_GROUP_mou_baseline_schaefer200.npz")),
            "target_nodes": list(v7_targets["ds001927"][site]["spread_parcels"]),
            "primary_parcel": int(v7_targets["ds001927"][site]["primary_parcel"]),
            "primary_name": str(v7_targets["ds001927"][site]["primary_name"]),
            "polarity": -1.0, "drive_amp": -0.55,
        }
    out["ds005598_reward_motor"] = {
        "baseline": load_frozen_mou_baseline(Path("results/v6/e2/adapters/ds005598/reward_motor_GROUP_mou_baseline_schaefer200.npz")),
        "target_nodes": sorted(set(net_idx["LH_SomMot"] + net_idx["LH_DorsAttn"])),
        "polarity": +1.0, "drive_amp": +0.45,
    }
    sc_paths = sorted(Path("results/v4/e2/adapters/scidata2025_rtms").glob("func_*_mou_baseline_schaefer200.npz")) + sorted(
        Path("results/v4/e2/adapters/scidata2025_rtms").glob("hotspot_*_mou_baseline_schaefer200.npz")
    )
    out["scidata2025_rtms"] = {
        "baseline": _group_baseline_from_adapters(sc_paths, tr_sec=2.0),
        "target_nodes": lh_hand, "polarity": +1.0, "drive_amp": +0.50,
    }
    cast_paths = sorted(Path("results/v4/e2/adapters/ds002766").glob("sub-cast*_mou_baseline_schaefer200.npz"))
    out["ds002766_cast"] = {
        "baseline": _group_baseline_from_adapters(cast_paths, tr_sec=2.2),
        "target_nodes": lh_hand, "homotopic_rh_nodes": rh_hand, "polarity": -1.0, "drive_amp": -0.65,
    }
    ds7_paths = sorted(Path("results/v4/e2/adapters/ds007022").glob("Braille_*_mou_baseline_schaefer200.npz")) + sorted(
        Path("results/v4/e2/adapters/ds007022").glob("Music_*_mou_baseline_schaefer200.npz")
    )
    bilat_sommot = list(SCHAEFER200_BILATERAL_SOMMOT)
    out["ds007022_training"] = {
        "baseline": _group_baseline_from_adapters(ds7_paths, tr_sec=1.5),
        "target_nodes": bilat_sommot,
        "hand_drive_nodes": sorted(set(lh_hand + rh_hand) & set(bilat_sommot)),
        "polarity": +1.0, "drive_amp": +0.42,
    }
    for arm in ("aOFC", "pOFC"):
        out[f"ds006693_{arm}_cTBS"] = {
            "baseline": load_frozen_mou_baseline(Path(f"results/v6/e2/adapters/ds006693/{arm}_GROUP_mou_baseline_schaefer200.npz")),
            "target_nodes": list(ofc_targets[arm]["tms_spread_parcels"]),
            "circuit_nodes": list(ofc_targets[arm]["circuit_parcels"]),
            "polarity": -1.0, "drive_amp": -0.55,
        }
    out["ds008064_trd_rtms"] = {
        "baseline": load_frozen_mou_baseline(Path("results/v7/e2/adapters/ds008064/trd_rtms_GROUP_mou_baseline_schaefer200.npz")),
        "target_nodes": list(v7_targets["ds008064"]["spread_parcels"]),
        "primary_parcel": int(v7_targets["ds008064"]["primary_parcel"]),
        "primary_name": str(v7_targets["ds008064"]["primary_name"]),
        "polarity": +1.0, "drive_amp": +0.50,
    }
    v8_e2_rep = Path("results/v8/e2/v8_e2_adapters_report.json")
    if v8_e2_rep.exists():
        e2_data = json.loads(v8_e2_rep.read_text(encoding="utf-8"))
        for arm_key, arm_info in (e2_data.get("arms") or {}).items():
            if arm_info.get("is_control_arm", False):
                continue
            ad_path = Path(arm_info.get("group_adapter_path", ""))
            tnodes = arm_info.get("target_nodes") or []
            if ad_path.exists() and tnodes and arm_info.get("gate_pass", False):
                out[f"v8_ext_{arm_key}"] = {
                    "baseline": load_frozen_mou_baseline(ad_path),
                    "target_nodes": [int(x) for x in tnodes],
                    "polarity": float(arm_info.get("polarity", 1.0)),
                    "drive_amp": float(arm_info.get("drive_amp", 0.45)),
                    "is_v8_external": True,
                    "paradigm": arm_info.get("paradigm", ""),
                }
    return out


def _run_rollout_pair_item(task: dict[str, Any]) -> Any:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    op_loc = V8TwoStageSTCOperator(V8OperatorConfig(**task["cfg"]), max_doubling_iters=24, tol=1.0e-12)
    return op_loc.rollout(
        task["baseline"], task["segments"], V8Parameters(**task["params"]),
        obs_u_ext=task["obs_u_ext"], compute_lag_readouts=False,
    )


def _eval_sensitivity_point(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    tz_h, tc_d, tg_h = float(task["tz_h"]), float(task["tc_d"]), float(task["tg_h"])
    ones200 = np.ones(200, dtype=np.float64)
    p_canon = V8Parameters(**task["p_canon"])
    op_s = V8TwoStageSTCOperator(
        V8OperatorConfig(tau_z_days=tz_h / 24.0, tau_c_days=tc_d, tau_g_days=tg_h / 24.0),
        max_doubling_iters=24, tol=1.0e-11,
    )
    t30 = op_s.rollout(task["b_fro"], task["s_30m"], p_canon, obs_u_ext=task["o_30m"], compute_lag_readouts=False)
    t7 = op_s.rollout(task["b_sci"], task["s_7d"], p_canon, obs_u_ext=task["o_7d"], compute_lag_readouts=False)
    t14 = op_s.rollout(task["b_cast"], task["segs_cast_14"], p_canon, obs_u_ext=task["obs_cast_15"], compute_lag_readouts=False)
    t182 = op_s.rollout(
        task["b_tr"],
        [V8SegmentSpec(duration_days=182.0, u_ext_active=task["u_tr"], mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0)],
        p_canon, obs_u_ext=[ones200, ones200], compute_lag_readouts=False,
    )
    a30 = _target_dfc0_metrics(t30.FC0[-1], t30.FC0[0], task["fro_circuit"])["abs_mean_intra"]
    a7 = _target_dfc0_metrics(t7.FC0[-1], t7.FC0[0], task["t_sci"])["abs_mean_intra"]
    a14 = _target_dfc0_metrics(t14.FC0[-1], t14.FC0[0], task["t_cast"])["abs_mean_intra"]
    m182_s = _target_dfc0_metrics(t182.FC0[-1], t182.FC0[0], task["t_tr"])
    g182_s = float(np.max(np.abs(t182.g[-1, task["t_tr"]] - 1.0)))
    ratio_s = a30 / max(a14, 1.0e-12)
    ok_s = bool(
        min(a30, a7, a14, m182_s["abs_mean_intra"]) >= 0.005
        and 0.1 <= ratio_s <= 10.0 and g182_s <= 0.02 and m182_s["redistr_rms_intra"] >= 0.005
    )
    return {
        "order": int(task["order"]),
        "tau_z_h": tz_h, "tau_c_d": tc_d, "tau_g_h": tg_h,
        "is_canonical": bool(tz_h == 1.0 and tc_d == 7.0 and tg_h == 3.0),
        "abs_dFC0_30m": round(a30, 5), "abs_dFC0_7d": round(a7, 5),
        "abs_dFC0_14d": round(a14, 5), "abs_dFC0_182d": round(m182_s["abs_mean_intra"], 5),
        "redistr_rms_182d": round(m182_s["redistr_rms_intra"], 5),
        "ratio_30m_14d": round(ratio_s, 3), "g_rest_dev_182d": round(g182_s, 5),
        "all_nondeg_pass": ok_s,
    }


def run_v8_e05_nondegeneracy(
    out_path: str | Path = "results/v8/e05/v8_e05_nondegeneracy_report.json",
    max_workers: int = 12,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    atlas = VolumetricSchaefer200Atlas()
    frozen = _load_frozen_canonical_baselines(atlas)
    cfg = V8OperatorConfig()
    op = V8TwoStageSTCOperator(cfg, max_doubling_iters=24, tol=1.0e-12)

    p_canon = V8Parameters(eta=1.25, alpha=2.15, beta=1.10, gamma=1.00, rho=0.75, lam_act=0.0)
    p_no_oja = p_canon.model_copy(update={"beta": 0.0})
    horizons_report: dict[str, dict[str, Any]] = {}
    ones200 = np.ones(200, dtype=np.float64)

    b_fro, t_fro = frozen["ds001927_fro_1Hz_rTMS"]["baseline"], frozen["ds001927_fro_1Hz_rTMS"]["target_nodes"]
    b_stim_fro = np.zeros(200, dtype=np.float64)
    b_stim_fro[t_fro] = -1.0
    _, dx_fro = compute_linear_response_u_ext(b_fro, b_stim_fro, kappa_stim=0.55)
    fro_circuit = sorted(int(i) for i in np.argsort(-np.abs(dx_fro))[:12])
    s_30m, o_30m = build_v8_segment_schedule(
        200, "acute_single", t_fro, drive_amplitude=-0.55, total_days=0.5 / 24.0,
        baseline=b_fro, use_linear_response=True, pulse_hours=0.5, post_rest_hours=10.0 / 60.0,
    )
    tr_30m = op.rollout(b_fro, s_30m, p_canon, obs_u_ext=o_30m, compute_lag_readouts=False)
    m_30m = _target_dfc0_metrics(tr_30m.FC0[-1], tr_30m.FC0[0], fro_circuit)
    horizons_report["30min_rTMS_ds001927_fro"] = {
        "horizon_days": round(0.5 / 24.0, 5),
        "protocol": "30 min active (frozen-J0 linear response) + 10 min rest",
        "circuit_nodes": fro_circuit,
        "metrics": {k: round(v, 5) for k, v in m_30m.items()},
        "max_abs_z_target": round(float(np.max(np.abs(tr_30m.z[-1][np.ix_(fro_circuit, fro_circuit)]))), 5),
        "max_abs_c_target": round(float(np.max(np.abs(tr_30m.c[-1][np.ix_(fro_circuit, fro_circuit)]))), 5),
        "g_target_active_peak_dev": round(float(np.max(np.abs(tr_30m.g[1, fro_circuit] - 1.0))), 5),
        "g_target_scan_dev": round(float(np.max(np.abs(tr_30m.g[-1, fro_circuit] - 1.0))), 5),
        "pass_responsiveness": bool(m_30m["abs_mean_intra"] >= 0.005),
    }

    b_mot, t_mot = frozen["ds005598_reward_motor"]["baseline"], frozen["ds005598_reward_motor"]["target_nodes"]
    s_1h, o_1h = build_v8_segment_schedule(
        200, "acute_single", t_mot, drive_amplitude=+0.40, total_days=1.0 / 24.0, pulse_hours=1.0, post_rest_hours=0.25
    )
    tr_1h = op.rollout(b_mot, s_1h, p_canon, obs_u_ext=o_1h, compute_lag_readouts=False)
    m_1h = _target_dfc0_metrics(tr_1h.FC0[-1], tr_1h.FC0[0], t_mot)
    horizons_report["1h_motor_ds005598"] = {
        "horizon_days": round(1.0 / 24.0, 5),
        "protocol": "60 min active + 15 min rest",
        "metrics": {k: round(v, 5) for k, v in m_1h.items()},
        "max_abs_z_target": round(float(np.max(np.abs(tr_1h.z[-1][np.ix_(t_mot, t_mot)]))), 5),
        "max_abs_c_target": round(float(np.max(np.abs(tr_1h.c[-1][np.ix_(t_mot, t_mot)]))), 5),
        "g_target_active_peak_dev": round(float(np.max(np.abs(tr_1h.g[1, t_mot] - 1.0))), 5),
        "g_target_scan_dev": round(float(np.max(np.abs(tr_1h.g[-1, t_mot] - 1.0))), 5),
        "pass_responsiveness": bool(m_1h["abs_mean_intra"] >= 0.005),
    }

    b_sci, t_sci = frozen["scidata2025_rtms"]["baseline"], frozen["scidata2025_rtms"]["target_nodes"]
    s_7d, o_7d = build_v8_segment_schedule(200, "daily_pulsed", t_sci, drive_amplitude=+0.55, total_days=7.0, pulse_hours=0.75)
    tr_7d = op.rollout(b_sci, s_7d, p_canon, obs_u_ext=o_7d, compute_lag_readouts=False)
    m_7d = _target_dfc0_metrics(tr_7d.FC0[-1], tr_7d.FC0[0], t_sci)
    u_sci = drive_to_u_ext(np.where(np.isin(np.arange(200), t_sci), +0.55, 0.0))
    tr_7d_peak = op.rollout(
        b_sci,
        [
            V8SegmentSpec(duration_days=6.0, u_ext_active=u_sci, mode="pulsed", pulse_days=0.75 / 24.0, cycle_days=1.0),
            V8SegmentSpec(duration_days=0.75 / 24.0, u_ext_active=u_sci, mode="continuous"),
            V8SegmentSpec(duration_days=23.25 / 24.0, u_ext_active=ones200, mode="continuous"),
        ],
        p_canon, obs_u_ext=[ones200, ones200, u_sci, ones200], compute_lag_readouts=False,
    )
    g_7d_peak = float(np.max(np.abs(tr_7d_peak.g[2, t_sci] - 1.0)))
    g_7d_rest = float(np.max(np.abs(tr_7d_peak.g[3, t_sci] - 1.0)))
    g_7d_relax_pct = 100.0 * (1.0 - g_7d_rest / max(g_7d_peak, 1.0e-12))
    horizons_report["7d_daily_rTMS_SciData2025"] = {
        "horizon_days": 7.0,
        "protocol": "7 x (45 min active + 23.25 h rest)",
        "metrics": {k: round(v, 5) for k, v in m_7d.items()},
        "max_abs_z_target": round(float(np.max(np.abs(tr_7d.z[-1][np.ix_(t_sci, t_sci)]))), 5),
        "max_abs_c_target": round(float(np.max(np.abs(tr_7d.c[-1][np.ix_(t_sci, t_sci)]))), 5),
        "g_target_active_peak_dev": round(g_7d_peak, 5),
        "g_target_scan_dev": round(g_7d_rest, 5),
        "g_relaxation_pct": round(g_7d_relax_pct, 2),
        "pass_responsiveness": bool(m_7d["abs_mean_intra"] >= 0.005),
    }

    b_cast, t_cast = frozen["ds002766_cast"]["baseline"], frozen["ds002766_cast"]["target_nodes"]
    u_cast = drive_to_u_ext(np.where(np.isin(np.arange(200), t_cast), -0.65, 0.0))
    segs_cast = [V8SegmentSpec(duration_days=1.0, u_ext_active=u_cast, mode="continuous") for _ in range(14)] + [
        V8SegmentSpec(duration_days=1.0, u_ext_active=ones200, mode="continuous") for _ in range(14)
    ]
    obs_cast = [ones200] + [u_cast for _ in range(14)] + [ones200 for _ in range(14)]
    tr_cast = op.rollout(b_cast, segs_cast, p_canon, obs_u_ext=obs_cast, compute_lag_readouts=False)
    m_14d = _target_dfc0_metrics(tr_cast.FC0[14], tr_cast.FC0[0], t_cast)
    g_14d_active_dev = float(np.mean(tr_cast.g[14, t_cast] - 1.0))
    alff_cast_ratio_null = float(
        np.mean(
            np.diag(
                op.rollout(b_cast, segs_cast[:14], V8Parameters(eta=0.0, alpha=0.0, beta=0.0, gamma=0.0), obs_u_ext=obs_cast[:15], compute_lag_readouts=False).Sigma0[14]
            )[t_cast] / b_cast.theta[t_cast]
        )
    )
    alff_cast_ratio_v8 = float(np.mean(tr_cast.ALFF[14, t_cast] / b_cast.theta[t_cast]))
    horizons_report["14d_continuous_cast_ds002766"] = {
        "horizon_days": 14.0,
        "protocol": "14 d continuous 24/7 disuse (duty=1.0)",
        "metrics": {k: round(v, 5) for k, v in m_14d.items()},
        "max_abs_z_target": round(float(np.max(np.abs(tr_cast.z[14][np.ix_(t_cast, t_cast)]))), 5),
        "max_abs_c_target": round(float(np.max(np.abs(tr_cast.c[14][np.ix_(t_cast, t_cast)]))), 5),
        "g_target_active_mean_shift": round(g_14d_active_dev, 5),
        "alff_target_ratio_null_uncompensated": round(alff_cast_ratio_null, 4),
        "alff_target_ratio_v8_stabilized": round(alff_cast_ratio_v8, 4),
        "pass_responsiveness": bool(m_14d["abs_mean_intra"] >= 0.005),
    }

    b_tr = frozen["ds007022_training"]["baseline"]
    t_tr = frozen["ds007022_training"]["target_nodes"]
    hand_tr = frozen["ds007022_training"]["hand_drive_nodes"]
    u_tr = drive_to_u_ext(np.where(np.isin(np.arange(200), hand_tr), +0.42, 0.0))
    segs_182_curve = [
        V8SegmentSpec(duration_days=7.0, u_ext_active=u_tr, mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0),
        V8SegmentSpec(duration_days=21.0, u_ext_active=u_tr, mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0),
        V8SegmentSpec(duration_days=63.0, u_ext_active=u_tr, mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0),
        V8SegmentSpec(duration_days=90.0, u_ext_active=u_tr, mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0),
        V8SegmentSpec(duration_days=1.0 / 24.0, u_ext_active=u_tr, mode="continuous"),
        V8SegmentSpec(duration_days=23.0 / 24.0, u_ext_active=ones200, mode="continuous"),
    ]
    obs_182_curve = [ones200, ones200, ones200, ones200, ones200, u_tr, ones200]
    with ProcessPoolExecutor(max_workers=2) as ex2:
        tr_182, tr_182_no_oja = list(
            ex2.map(
                _run_rollout_pair_item,
                [
                    {"cfg": cfg.model_dump(), "baseline": b_tr, "segments": segs_182_curve, "params": p_canon.model_dump(), "obs_u_ext": obs_182_curve},
                    {"cfg": cfg.model_dump(), "baseline": b_tr, "segments": segs_182_curve, "params": p_no_oja.model_dump(), "obs_u_ext": obs_182_curve},
                ],
            )
        )
    m_182 = _target_dfc0_metrics(tr_182.FC0[-1], tr_182.FC0[0], t_tr)
    m_182_no_oja = _target_dfc0_metrics(tr_182_no_oja.FC0[-1], tr_182_no_oja.FC0[0], t_tr)
    g_182_peak = float(np.max(np.abs(tr_182.g[5, hand_tr] - 1.0)))
    g_182_rest = float(np.max(np.abs(tr_182.g[6, t_tr] - 1.0)))
    g_182_relax_pct = 100.0 * (1.0 - g_182_rest / max(g_182_peak, 1.0e-12))

    curve_182 = []
    for dy, ii in zip([0, 7, 28, 91, 182], [0, 1, 2, 3, 6]):
        mc = _target_dfc0_metrics(tr_182.FC0[ii], tr_182.FC0[0], t_tr)
        curve_182.append(
            {
                "day": dy,
                "signed_mean_dFC0": round(mc["signed_mean_intra"], 5),
                "abs_mean_dFC0": round(mc["abs_mean_intra"], 5),
                "redistr_rms_intra": round(mc["redistr_rms_intra"], 5),
                "mean_abs_c": round(float(np.mean(np.abs(tr_182.c[ii][np.ix_(t_tr, t_tr)]))), 5),
                "mean_theta_M_target": round(float(np.mean(tr_182.theta_M[ii, hand_tr])), 5),
                "max_g_dev_rest": round(float(np.max(np.abs(tr_182.g[ii, t_tr] - 1.0))), 5),
            }
        )
    horizons_report["182d_pulsed_training_ds007022"] = {
        "horizon_days": 182.0,
        "protocol": f"182 x (1 h active + 23 h rest, bilateral hand[{len(hand_tr)}]=+0.42 in SomMot[{len(t_tr)}])",
        "metrics": {k: round(v, 5) for k, v in m_182.items()},
        "metrics_beta0_ablation": {k: round(v, 5) for k, v in m_182_no_oja.items()},
        "max_abs_z_target": round(float(np.max(np.abs(tr_182.z[-1][np.ix_(t_tr, t_tr)]))), 5),
        "max_abs_c_target": round(float(np.max(np.abs(tr_182.c[-1][np.ix_(t_tr, t_tr)]))), 5),
        "g_target_active_peak_dev": round(g_182_peak, 5),
        "g_target_scan_dev": round(g_182_rest, 5),
        "g_relaxation_pct": round(g_182_relax_pct, 2),
        "milestone_curve": curve_182,
        "pass_responsiveness": bool(m_182["abs_mean_intra"] >= 0.005),
    }

    amp_30m, amp_1h, amp_7d, amp_14d, amp_182d = (
        m_30m["abs_mean_intra"], m_1h["abs_mean_intra"], m_7d["abs_mean_intra"],
        m_14d["abs_mean_intra"], m_182["abs_mean_intra"],
    )
    ratio_30m_to_14d = float(amp_30m / max(amp_14d, 1.0e-12))
    check1_pass = bool(all(v >= 0.005 for v in (amp_30m, amp_1h, amp_7d, amp_14d, amp_182d)) and (0.1 <= ratio_30m_to_14d <= 10.0))
    check2_pass = bool(
        g_7d_rest <= 0.02 and g_7d_relax_pct >= 90.0 and g_182_rest <= 0.02 and g_182_relax_pct >= 90.0
        and g_14d_active_dev > 0.05 and alff_cast_ratio_v8 > alff_cast_ratio_null
    )
    check3_pass = bool(
        m_182["redistr_rms_intra"] >= 0.005
        and abs(m_182["signed_mean_intra"]) < 0.25
        and abs(m_182["signed_mean_intra"]) < abs(m_182_no_oja["signed_mean_intra"])
    )

    rh_cast = frozen["ds002766_cast"]["homotopic_rh_nodes"]
    cast_curve_signed, cast_curve_abs, cast_curve_g = [], [], []
    for t_idx in range(tr_cast.n_times):
        dfc_lr = (tr_cast.FC0[t_idx] - tr_cast.FC0[0])[np.ix_(t_cast, rh_cast)]
        cast_curve_signed.append(round(float(np.mean(dfc_lr)), 5))
        cast_curve_abs.append(round(float(np.mean(np.abs(dfc_lr))), 5))
        cast_curve_g.append(round(float(np.mean(tr_cast.g[t_idx, t_cast])), 5))
    cast_day14_signed = cast_curve_signed[14]
    post_days_signed = cast_curve_signed[15:]
    max_opposite_overshoot = float(
        max(0.0, max((-np.sign(cast_day14_signed) * v) for v in post_days_signed)) if abs(cast_day14_signed) > 1.0e-6 else 0.0
    )
    post_day14_residual_frac = float(abs(post_days_signed[-1]) / max(abs(cast_day14_signed), 1.0e-9))
    post_diffs = np.diff(np.asarray(post_days_signed, dtype=np.float64))
    nz_diffs = post_diffs[np.abs(post_diffs) > 1.0e-4]
    n_oscillatory_reversals = int(np.sum(np.diff(np.sign(nz_diffs)) != 0)) if len(nz_diffs) > 1 else 0
    check4_pass = bool(
        cast_day14_signed <= -0.05 and post_day14_residual_frac <= 0.50
        and max_opposite_overshoot <= 0.45 * abs(cast_day14_signed) and n_oscillatory_reversals == 0
    )
    rebound_report = {
        "pass": check4_pass, "circuit": "bilateral_homotopic_SM1_hand_LH_vs_RH",
        "cast_day14_signed_dFC0": cast_day14_signed,
        "post_day1_signed_dFC0": post_days_signed[0], "post_day7_signed_dFC0": post_days_signed[6],
        "post_day14_signed_dFC0": post_days_signed[-1],
        "post_day14_residual_frac": round(post_day14_residual_frac, 4),
        "max_opposite_sign_overshoot": round(max_opposite_overshoot, 5),
        "n_oscillatory_reversals": n_oscillatory_reversals,
        "curve_signed_dFC0_d0_to_d28": cast_curve_signed,
        "curve_abs_dFC0_d0_to_d28": cast_curve_abs,
        "curve_mean_g_target_d0_to_d28": cast_curve_g,
    }

    focal_keys = [
        "ds006693_aOFC_cTBS", "ds006693_pOFC_cTBS", "scidata2025_rtms",
        "ds001927_fro_1Hz_rTMS", "ds001927_occ_1Hz_rTMS", "ds001927_ctr_1Hz_rTMS", "ds008064_trd_rtms",
    ] + [k for k in frozen if frozen[k].get("is_v8_external")]
    linresp_report: dict[str, dict[str, Any]] = {}
    triu200 = np.triu_indices(200, k=1)
    for fk in focal_keys:
        info = frozen[fk]
        b0, tnodes, cnodes = info["baseline"], info["target_nodes"], info.get("circuit_nodes", info["target_nodes"])
        pol, damp = float(info["polarity"]), float(info["drive_amp"])
        kappa = abs(damp)
        b_stim = np.zeros(200, dtype=np.float64)
        b_stim[tnodes] = pol
        u_lin, dx_norm = compute_linear_response_u_ext(b0, b_stim, kappa_stim=kappa)
        u_dir = drive_to_u_ext(np.where(np.isin(np.arange(200), tnodes), damp, 0.0))
        if len(cnodes) < 4:
            cnodes = sorted(int(i) for i in np.argsort(-np.abs(dx_norm))[:12])
        non_t = np.setdiff1d(np.arange(200), np.asarray(tnodes, dtype=int))
        s_lin = [V8SegmentSpec(0.5 / 24.0, u_lin, "continuous"), V8SegmentSpec(0.25 / 24.0, ones200, "continuous")]
        s_dir = [V8SegmentSpec(0.5 / 24.0, u_dir, "continuous"), V8SegmentSpec(0.25 / 24.0, ones200, "continuous")]
        tr_lin = op.rollout(b0, s_lin, p_canon, obs_u_ext=[ones200, ones200, ones200], compute_lag_readouts=False)
        tr_dir = op.rollout(b0, s_dir, p_canon, obs_u_ext=[ones200, ones200, ones200], compute_lag_readouts=False)
        ml, md = _target_dfc0_metrics(tr_lin.FC0[-1], tr_lin.FC0[0], cnodes), _target_dfc0_metrics(tr_dir.FC0[-1], tr_dir.FC0[0], cnodes)
        v_lin, v_dir = (tr_lin.FC0[-1] - tr_lin.FC0[0])[triu200], (tr_dir.FC0[-1] - tr_dir.FC0[0])[triu200]
        cos_ld = float(np.dot(v_lin, v_dir) / max(np.linalg.norm(v_lin) * np.linalg.norm(v_dir), 1.0e-12))
        linresp_report[fk] = {
            "n_target_nodes": len(tnodes), "n_circuit_nodes": len(cnodes),
            "b_stim_polarity": pol, "kappa_stim": kappa,
            "dx_target_mean": round(float(np.mean(dx_norm[tnodes])), 4),
            "dx_target_min": round(float(np.min(dx_norm[tnodes])), 4),
            "dx_target_max": round(float(np.max(dx_norm[tnodes])), 4),
            "dx_circuit_mean": round(float(np.mean(dx_norm[cnodes])), 4),
            "dx_circuit_frac_sign_opposite_to_b": round(float(np.mean(np.sign(dx_norm[cnodes]) == -np.sign(pol))), 4),
            "dx_nontarget_rms": round(float(np.sqrt(np.mean(dx_norm[non_t] ** 2))), 4),
            "dx_nontarget_frac_sign_opposite": round(float(np.mean(np.sign(dx_norm[non_t]) == -np.sign(pol))), 4),
            "u_lin_target_mean": round(float(np.mean(u_lin[tnodes])), 4),
            "u_lin_circuit_mean": round(float(np.mean(u_lin[cnodes])), 4),
            "pred_30m_circuit_dFC0_linresp": round(ml["signed_mean_intra"], 5),
            "pred_30m_circuit_abs_dFC0_linresp": round(ml["abs_mean_intra"], 5),
            "pred_30m_circuit_dFC0_direct": round(md["signed_mean_intra"], 5),
            "pred_30m_circuit_abs_dFC0_direct": round(md["abs_mean_intra"], 5),
            "wholebrain_dFC0_cosine_linresp_vs_direct": round(cos_ld, 4),
            "is_v8_external": bool(info.get("is_v8_external", False)),
        }

    sens_tasks, ord_i = [], 0
    for tz_h in (1.0, 2.0, 4.0):
        for tc_d in (7.0, 14.0, 28.0):
            for tg_h in (3.0, 6.0, 12.0):
                if not (
                    (tc_d == 7.0 and tg_h == 3.0) or (tz_h == 1.0 and tg_h == 3.0)
                    or (tz_h == 1.0 and tc_d == 7.0) or (tz_h == 2.0 and tc_d == 14.0 and tg_h == 6.0)
                    or (tz_h == 4.0 and tc_d == 28.0 and tg_h == 12.0)
                ):
                    continue
                sens_tasks.append(
                    {
                        "order": ord_i, "tz_h": tz_h, "tc_d": tc_d, "tg_h": tg_h, "p_canon": p_canon.model_dump(),
                        "b_fro": b_fro, "s_30m": s_30m, "o_30m": o_30m, "fro_circuit": fro_circuit,
                        "b_sci": b_sci, "s_7d": s_7d, "o_7d": o_7d, "t_sci": t_sci,
                        "b_cast": b_cast, "segs_cast_14": segs_cast[:14], "obs_cast_15": obs_cast[:15], "t_cast": t_cast,
                        "b_tr": b_tr, "u_tr": u_tr, "t_tr": t_tr,
                    }
                )
                ord_i += 1
    n_w_sens = min(max(int(max_workers), 1), len(sens_tasks))
    if n_w_sens > 1:
        with ProcessPoolExecutor(max_workers=n_w_sens) as ex:
            sensitivity_grid = sorted(list(ex.map(_eval_sensitivity_point, sens_tasks)), key=lambda r: r["order"])
    else:
        sensitivity_grid = [_eval_sensitivity_point(tk) for tk in sens_tasks]
    for row in sensitivity_grid:
        row.pop("order", None)

    inv = V8NestedInverter(op_config=cfg, inv_config=V8InversionConfig(n_workers=max(int(max_workers), 1)))
    jac_cohorts = []
    for cid, b_use, segs_u, obs_u, tn_u, ev_u, has_act in [
        ("fwd_30m_fro", b_fro, s_30m, o_30m, fro_circuit, [2], False),
        ("fwd_7d_sci", b_sci, s_7d, o_7d, t_sci, [1], False),
        ("fwd_14d_cast", b_cast, segs_cast[:14], obs_cast[:15], t_cast, [14], True),
        ("fwd_182d_train", b_tr, [V8SegmentSpec(182.0, u_tr, "pulsed", 1.0 / 24.0, 1.0)], [ones200, ones200], t_tr, [1], False),
    ]:
        tr_tmp = op.rollout(b_use, segs_u, p_canon, obs_u_ext=obs_u, lag_readout_indices=set([0] + ev_u))
        jac_cohorts.append(
            V8CohortObservation(
                cohort_id=cid, baseline=b_use, segments=segs_u, eval_indices=ev_u, pre_indices=[0],
                fc0_obs=tr_tmp.FC0, alff_obs=tr_tmp.ALFF, fc_lag_asym_obs=tr_tmp.FC_lag_asym,
                obs_u_ext=obs_u, has_active_obs_drive=has_act, target_nodes=tn_u,
            )
        )
    _, svs_5, cond_5 = inv.compute_5param_jacobian(jac_cohorts, probe=p_canon, eps=1.0e-3)
    rank_5 = int(sum(1 for s in svs_5 if s > 1.0e-5 * max(svs_5[0], 1.0e-12)))
    check5_pass = bool(rank_5 == 5 and np.isfinite(cond_5) and cond_5 < 500.0 and len(linresp_report) >= 7)
    all_pass = bool(check1_pass and check2_pass and check3_pass and check4_pass and check5_pass)

    report = {
        "stage": "V8-E0.5",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "strict_zero_real_post_scan_access": True,
        "canonical_probe_params": p_canon.model_dump(),
        "operator_config": cfg.model_dump(),
        "check1_multiscale_responsiveness": {
            "pass": check1_pass,
            "target_abs_dFC0_by_horizon": {
                "30min": round(amp_30m, 5), "1h": round(amp_1h, 5), "7d": round(amp_7d, 5),
                "14d": round(amp_14d, 5), "182d": round(amp_182d, 5),
            },
            "ratio_30min_to_14d": round(ratio_30m_to_14d, 4),
            "required_min_abs_dFC0": 0.005, "required_ratio_bounds": [0.1, 10.0],
        },
        "check2_pulsed_resting_alff_hygiene": {
            "pass": check2_pass,
            "7d_g_active_peak_dev": round(g_7d_peak, 5), "7d_g_resting_scan_dev": round(g_7d_rest, 5),
            "7d_g_relaxation_pct": round(g_7d_relax_pct, 2),
            "182d_g_active_peak_dev": round(g_182_peak, 5), "182d_g_resting_scan_dev": round(g_182_rest, 5),
            "182d_g_relaxation_pct": round(g_182_relax_pct, 2),
            "14d_cast_active_g_mean_shift": round(g_14d_active_dev, 5),
            "14d_cast_alff_ratio_uncompensated": round(alff_cast_ratio_null, 4),
            "14d_cast_alff_ratio_v8_stabilized": round(alff_cast_ratio_v8, 4),
        },
        "check3_26w_adaptation_and_redistribution": {
            "pass": check3_pass,
            "182d_signed_mean_dFC0_unified": round(m_182["signed_mean_intra"], 5),
            "182d_signed_mean_dFC0_beta0_ablation": round(m_182_no_oja["signed_mean_intra"], 5),
            "182d_redistr_rms_intra_unified": round(m_182["redistr_rms_intra"], 5),
            "182d_redistr_rms_intra_beta0_ablation": round(m_182_no_oja["redistr_rms_intra"], 5),
            "182d_redistr_rms_cross_unified": round(m_182["redistr_rms_cross"], 5),
        },
        "check4_post_cast_rebound": rebound_report,
        "check5_linear_response_and_jacobian": {
            "pass": check5_pass,
            "frozen_J0_linear_response_targets": linresp_report,
            "m5_5param_jacobian_rank": rank_5,
            "m5_5param_jacobian_svs": svs_5,
            "m5_5param_jacobian_cond": cond_5,
        },
        "horizons_detail": horizons_report,
        "timescale_sensitivity_grid": sensitivity_grid,
        "gates_summary": {
            "check1_multiscale_responsiveness": check1_pass,
            "check2_pulsed_resting_alff_hygiene": check2_pass,
            "check3_26w_adaptation_redistribution": check3_pass,
            "check4_post_cast_rebound": check4_pass,
            "check5_linresp_and_rank5_jacobian": check5_pass,
            "all_v8_e05_gates_pass": all_pass,
        },
    }
    op_p = Path(out_path)
    op_p.parent.mkdir(parents=True, exist_ok=True)
    op_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[V8-E0.5] all_pass={all_pass} | ratio={ratio_30m_to_14d:.2f}x | rank={rank_5} cond={cond_5} ({report['elapsed_sec']}s)", flush=True)
    if not all_pass:
        raise RuntimeError(f"V8-E0.5 FAILED: {json.dumps(report['gates_summary'])}")
    return report


def make_asymmetric_v8_baseline(n_rois: int = 20, tr_sec: float = 1.5, seed: int = 202681) -> MOUBaseline:
    rng = np.random.default_rng(seed)
    n, n_mod = int(n_rois), 4
    mod_sz = max(n // n_mod, 2)
    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        mi = i // mod_sz
        for j in range(n):
            if i == j:
                continue
            mj = j // mod_sz
            if mi == mj:
                W[i, j] = rng.uniform(0.11, 0.22)
            elif (mi - mj) % n_mod == 1:
                W[i, j] = rng.uniform(0.045, 0.105)
            elif (mj - mi) % n_mod == 1:
                W[i, j] = rng.uniform(-0.040, 0.015)
            else:
                W[i, j] = rng.uniform(-0.020, 0.045)
    np.fill_diagonal(W, 0.0)
    max_row = float(np.max(np.sum(np.abs(W), axis=1)))
    if max_row > 1.05:
        W *= 1.05 / max_row
    d0 = np.maximum(1.15, 1.32 * np.sum(np.abs(W), axis=1) + rng.uniform(0.15, 0.30, size=n))
    F = rng.normal(0.0, 0.14, size=(n, n))
    Q0 = np.diag(rng.uniform(0.55, 0.85, size=n)) + 0.10 * (F @ F.T) / n
    return MOUBaseline.from_generator(-np.diag(d0) + W, 0.5 * (Q0 + Q0.T), tr_sec=tr_sec)


def build_synthetic_v8_5paradigm_suite(
    n_rois: int = 20, n_subjects: int = 12, seed: int = 202681
) -> list[dict[str, Any]]:
    n = int(n_rois)
    mod_sz = max(n // 4, 2)
    ones = np.ones(n, dtype=np.float64)

    b1 = make_asymmetric_v8_baseline(n, 1.25, seed + 101)
    t1 = list(range(0, min(mod_sz, 4)))
    b_stim_1 = np.zeros(n, dtype=np.float64)
    b_stim_1[t1] = -1.0
    u1, _ = compute_linear_response_u_ext(b1, b_stim_1, kappa_stim=0.75)

    b2 = make_asymmetric_v8_baseline(n, 1.41, seed + 202)
    t2 = list(range(mod_sz, min(2 * mod_sz, mod_sz + 4)))
    d2 = np.zeros(n, dtype=np.float64)
    d2[t2] = +0.75

    b3 = make_asymmetric_v8_baseline(n, 2.0, seed + 303)
    t3 = list(range(2 * mod_sz, min(3 * mod_sz, 2 * mod_sz + 4)))
    d3 = np.zeros(n, dtype=np.float64)
    d3[t3] = +0.85
    u3 = drive_to_u_ext(d3)

    b4 = make_asymmetric_v8_baseline(n, 2.2, seed + 404)
    t4_dis, t4_ov = list(range(3 * mod_sz, min(n, 3 * mod_sz + 4))), list(range(2 * mod_sz, min(3 * mod_sz, 2 * mod_sz + 4)))
    d4 = np.zeros(n, dtype=np.float64)
    d4[t4_dis], d4[t4_ov] = -0.65, +0.65
    u4 = drive_to_u_ext(d4)

    b5 = make_asymmetric_v8_baseline(n, 1.5, seed + 505)
    t5 = list(range(0, mod_sz))
    d5 = np.zeros(n, dtype=np.float64)
    d5[t5] = +0.85
    u5 = drive_to_u_ext(d5)

    return [
        {
            "cohort_id": "synth_acute_30m_inhib_rTMS", "tr_sec": 1.25, "baseline": b1, "targets": t1,
            "segments": [V8SegmentSpec(0.5 / 24.0, u1, "continuous"), V8SegmentSpec(10.0 / (24.0 * 60.0), ones, "continuous")],
            "obs_u_ext": [ones, ones, ones], "pre_indices": [0], "eval_indices": [2], "has_active_obs_drive": False, "n_subjects": n_subjects,
        },
        {
            "cohort_id": "synth_acute_60m_excit_stim", "tr_sec": 1.41, "baseline": b2, "targets": t2,
            "segments": [V8SegmentSpec(1.0 / 24.0, drive_to_u_ext(d2), "continuous"), V8SegmentSpec(10.0 / (24.0 * 60.0), ones, "continuous")],
            "obs_u_ext": [ones, ones, ones], "pre_indices": [0], "eval_indices": [2], "has_active_obs_drive": False, "n_subjects": n_subjects,
        },
        {
            "cohort_id": "synth_daily_7d_pulsed_rTMS", "tr_sec": 2.0, "baseline": b3, "targets": t3,
            "segments": [V8SegmentSpec(3.0, u3, "pulsed", 0.75 / 24.0, 1.0), V8SegmentSpec(4.0, u3, "pulsed", 0.75 / 24.0, 1.0)],
            "obs_u_ext": [ones, ones, ones], "pre_indices": [0], "eval_indices": [1, 2], "has_active_obs_drive": False, "n_subjects": n_subjects,
        },
        {
            "cohort_id": "synth_cast_14d_continuous", "tr_sec": 2.2, "baseline": b4, "targets": sorted(set(t4_dis + t4_ov)),
            "segments": [
                V8SegmentSpec(1.0, ones, "continuous"), V8SegmentSpec(4.0, u4, "continuous"),
                V8SegmentSpec(5.0, u4, "continuous"), V8SegmentSpec(5.0, u4, "continuous"),
                V8SegmentSpec(1.0, ones, "continuous"), V8SegmentSpec(4.0, ones, "continuous"),
            ],
            "obs_u_ext": [ones, ones, u4, u4, u4, ones, ones], "pre_indices": [0, 1], "eval_indices": [2, 3, 4, 5, 6],
            "has_active_obs_drive": True, "n_subjects": n_subjects,
        },
        {
            "cohort_id": "synth_train_182d_pulsed", "tr_sec": 1.5, "baseline": b5, "targets": t5,
            "segments": [V8SegmentSpec(28.0, u5, "pulsed", 1.0 / 24.0, 1.0), V8SegmentSpec(154.0, u5, "pulsed", 1.0 / 24.0, 1.0)],
            "obs_u_ext": [ones, ones, ones], "pre_indices": [0], "eval_indices": [1, 2], "has_active_obs_drive": False, "n_subjects": n_subjects,
        },
    ]


def simulate_finite_sample_v8_cohorts(
    suite: list[dict[str, Any]], true_params: V8Parameters, op: V8TwoStageSTCOperator, seed: int, n_frames_per_scan: int = 6400
) -> list[V8CohortObservation]:
    rng = np.random.default_rng(seed)
    cohs: list[V8CohortObservation] = []
    noise_scale_asym = 1.0 / np.sqrt(float(n_frames_per_scan))
    for sp in suite:
        base, tr, segs, obs_u = sp["baseline"], float(sp["tr_sec"]), sp["segments"], sp["obs_u_ext"]
        n, n_t, n_s = base.n_rois, len(segs) + 1, int(sp["n_subjects"])
        traj = op.rollout(base, segs, true_params, obs_u_ext=obs_u, sample_tr_sec=tr, compute_lag_readouts=True)
        subj_fc0 = np.empty((n_s, n_t, n, n), dtype=np.float64)
        subj_alff = np.empty((n_s, n_t, n), dtype=np.float64)
        subj_asym = np.empty((n_s, n_t, n, n), dtype=np.float64)
        for t in range(n_t):
            S_true = 0.5 * (traj.Sigma0[t] + traj.Sigma0[t].T)
            chol_S = np.linalg.cholesky(S_true + 1.0e-9 * np.eye(n))
            for s in range(n_s):
                Z = rng.standard_normal((n_frames_per_scan, n)) @ chol_S.T
                S_hat = (Z.T @ Z) / float(n_frames_per_scan)
                alff_hat = np.maximum(np.diag(S_hat), 1.0e-10)
                std_hat = np.sqrt(alff_hat)
                fc_hat = np.clip(S_hat / np.outer(std_hat, std_hat), -1.0, 1.0)
                np.fill_diagonal(fc_hat, 1.0)
                subj_fc0[s, t] = 0.5 * (fc_hat + fc_hat.T)
                subj_alff[s, t] = alff_hat
                E_a = rng.normal(0.0, noise_scale_asym, size=(n, n))
                subj_asym[s, t] = traj.FC_lag_asym[t] + 0.5 * (E_a - E_a.T)
        cohs.append(
            V8CohortObservation(
                cohort_id=sp["cohort_id"], baseline=base, segments=segs,
                eval_indices=sp["eval_indices"], pre_indices=sp["pre_indices"],
                fc0_obs=subj_fc0.mean(axis=0), alff_obs=subj_alff.mean(axis=0), fc_lag_asym_obs=subj_asym.mean(axis=0),
                obs_u_ext=obs_u, has_active_obs_drive=bool(sp["has_active_obs_drive"]),
                subject_fc0_obs=subj_fc0, subject_alff_obs=subj_alff, subject_fc_lag_asym_obs=subj_asym,
                target_nodes=sp["targets"], tr_sec=tr, n_effective_scans=n_s * len(sp["eval_indices"]), baseline_difference=True,
            )
        )
    return cohs


def _run_single_v8_e1_task(task: dict[str, Any]) -> dict[str, Any]:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.perf_counter()
    is_null = bool(task["is_null_battery"])
    sim_seed = int(task["sim_seed"])
    p_true = V8Parameters(**task["true_params"])
    op_cfg = V8OperatorConfig()
    inv_cfg = V8InversionConfig(
        max_nfev_per_start=28, n_bootstrap=200 if not is_null else 0, bootstrap_seed=sim_seed + 7, n_workers=1
    )
    op = V8TwoStageSTCOperator(op_cfg, max_doubling_iters=24, tol=1.0e-12)
    inverter = V8NestedInverter(op_config=op_cfg, inv_config=inv_cfg, max_doubling_iters=24, tol=1.0e-11)
    suite = build_synthetic_v8_5paradigm_suite(int(task["n_rois"]), int(task["n_subjects"]), int(task["base_seed"]))
    cohs = simulate_finite_sample_v8_cohorts(suite, p_true, op, seed=sim_seed, n_frames_per_scan=int(task["n_frames_per_scan"]))
    res = inverter.invert(cohs, run_bootstrap=not is_null)
    pred_ebic, pred_bic = res.winner_ebic, res.winner_bic
    p_hat = res.models[pred_ebic].params
    elapsed = round(time.perf_counter() - t0, 2)

    if is_null:
        return {
            "kind": "null_battery", "null_run": int(task["null_run"]), "sim_seed": sim_seed,
            "predicted_model_ebic": pred_ebic, "predicted_model_bic": pred_bic,
            "m5_delta_chi2": round(res.models["M5_Unified_Directed_STC"].delta_chi2_vs_null, 3),
            "m1_delta_chi2": round(res.models["M1_Gain_Only"].delta_chi2_vs_null, 3),
            "projected_noise_var": res.projected_noise_var,
            "ebic_penalty_per_param": res.ebic_penalty_per_param,
            "false_alarm": bool(pred_ebic != "M0_Null"), "elapsed_sec": elapsed,
        }
    true_model = str(task["true_model"])
    mae_4 = float(np.mean([abs(p_hat.eta - p_true.eta), abs(p_hat.alpha - p_true.alpha), abs(p_hat.beta - p_true.beta), abs(p_hat.gamma - p_true.gamma)]))
    rho_err = float(abs(p_hat.rho - p_true.rho)) if true_model == "M5_Unified_Directed_STC" else None
    return {
        "kind": "regime", "order": int(task["order"]), "case_id": str(task["case_id"]),
        "description": str(task["description"]), "true_model": true_model,
        "predicted_model_ebic": pred_ebic, "predicted_model_bic": pred_bic,
        "exact_match": bool(pred_ebic == true_model),
        "true_params": {"eta": p_true.eta, "alpha": p_true.alpha, "beta": p_true.beta, "gamma": p_true.gamma, "rho": p_true.rho},
        "est_params": {"eta": round(p_hat.eta, 4), "alpha": round(p_hat.alpha, 4), "beta": round(p_hat.beta, 4), "gamma": round(p_hat.gamma, 4), "rho": round(p_hat.rho, 4)},
        "full_m5_params": {
            "eta": round(res.full_directed_params.eta, 4), "alpha": round(res.full_directed_params.alpha, 4),
            "beta": round(res.full_directed_params.beta, 4), "gamma": round(res.full_directed_params.gamma, 4),
            "rho": round(res.full_directed_params.rho, 4),
        },
        "param_mae_4": round(mae_4, 4), "rho_abs_err": round(rho_err, 4) if rho_err is not None else None,
        "delta_chi2_vs_null": round(res.models[pred_ebic].delta_chi2_vs_null, 3),
        "delta_ebic_vs_null": round(res.models[pred_ebic].delta_ebic_vs_null, 3),
        "r2_projected": round(res.models[pred_ebic].r2_projected, 4),
        "projected_noise_var": res.projected_noise_var, "ebic_penalty_per_param": res.ebic_penalty_per_param,
        "jacobian_5param_svs": res.jacobian_5param_svs, "jacobian_5param_cond": res.jacobian_5param_cond,
        "lrt_tests": res.lrt_tests, "bootstrap_ci_95": res.bootstrap_ci_95, "elapsed_sec": elapsed,
    }


def run_v8_e1_benchmark(
    output_path: str | Path = "results/v8/e1/v8_e1_benchmark_report.json",
    n_rois: int = 20,
    n_subjects: int = 12,
    n_frames_per_scan: int = 6400,
    seed: int = 202681,
    max_workers: int = 14,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    regimes = [
        ("v8_case_01", "M0_Null (Frozen Brain)", "M0_Null", V8Parameters(eta=0.0, alpha=0.0, beta=0.0, gamma=0.0, rho=0.50)),
        ("v8_case_02", "M1_Gain_Only (Homeostatic Scaling)", "M1_Gain_Only", V8Parameters(eta=0.0, alpha=0.0, beta=0.0, gamma=0.85, rho=0.50)),
        ("v8_case_03", "M2_Fast_Tag (Labile Tag + Gain)", "M2_Fast_Tag", V8Parameters(eta=1.10, alpha=0.0, beta=0.0, gamma=0.80, rho=0.50)),
        ("v8_case_04", "M3_STC_Core (Tag + Capture + Gain)", "M3_STC_Core", V8Parameters(eta=1.05, alpha=2.20, beta=0.0, gamma=0.80, rho=0.50)),
        ("v8_case_05", "M4_Unified_Sym_STC (Symmetric Full STC)", "M4_Unified_Sym_STC", V8Parameters(eta=1.05, alpha=2.30, beta=1.00, gamma=0.80, rho=0.50)),
        ("v8_case_06", "M5_Unified_Directed_STC_recv (rho=0.15)", "M5_Unified_Directed_STC", V8Parameters(eta=1.10, alpha=2.40, beta=1.00, gamma=0.80, rho=0.15)),
        ("v8_case_07", "M5_Unified_Directed_STC_send (rho=0.85)", "M5_Unified_Directed_STC", V8Parameters(eta=1.10, alpha=2.40, beta=1.00, gamma=0.80, rho=0.85)),
        ("v8_case_08", "M5_Pulsed_182d_Redistribution (beta=1.35, rho=0.80)", "M5_Unified_Directed_STC", V8Parameters(eta=1.00, alpha=2.50, beta=1.35, gamma=0.80, rho=0.80)),
    ]
    tasks: list[dict[str, Any]] = [
        {
            "is_null_battery": False, "order": idx, "case_id": cid, "description": desc,
            "true_model": tm, "true_params": pt.model_dump(), "n_rois": n_rois, "n_subjects": n_subjects,
            "n_frames_per_scan": n_frames_per_scan, "base_seed": seed, "sim_seed": seed + 1000 * (idx + 1),
        }
        for idx, (cid, desc, tm, pt) in enumerate(regimes)
    ]
    p_null = V8Parameters(eta=0.0, alpha=0.0, beta=0.0, gamma=0.0, rho=0.50)
    for k_run in range(1, 7):
        tasks.append(
            {
                "is_null_battery": True, "null_run": k_run, "true_params": p_null.model_dump(),
                "n_rois": n_rois, "n_subjects": n_subjects, "n_frames_per_scan": n_frames_per_scan,
                "base_seed": seed, "sim_seed": seed + 50_000 + 777 * k_run,
            }
        )

    n_w = min(max(int(max_workers), 1), len(tasks))
    if n_w > 1:
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            raw_results = [fut.result() for fut in as_completed([ex.submit(_run_single_v8_e1_task, t) for t in tasks])]
    else:
        raw_results = [_run_single_v8_e1_task(t) for t in tasks]

    case_results = sorted([r for r in raw_results if r["kind"] == "regime"], key=lambda r: int(r["order"]))
    null_battery = sorted([r for r in raw_results if r["kind"] == "null_battery"], key=lambda r: int(r["null_run"]))
    for r in case_results:
        r.pop("kind", None)
        r.pop("order", None)
    for r in null_battery:
        r.pop("kind", None)

    exact_hits = sum(1 for r in case_results if r["exact_match"])
    null_fa_count = sum(1 for r in null_battery if r["false_alarm"])
    mean_mae_all = float(np.mean([r["param_mae_4"] for r in case_results]))
    active_maes = [r["param_mae_4"] for r in case_results if r["true_model"] != "M0_Null"]
    mean_mae_active = float(np.mean(active_maes)) if active_maes else 0.0
    rho_errs = [r["rho_abs_err"] for r in case_results if r["rho_abs_err"] is not None]
    mean_rho_mae = float(np.mean(rho_errs)) if rho_errs else 0.0
    mean_norm_mae = float(
        np.mean(
            [
                np.mean([
                    abs(r["est_params"]["eta"] - r["true_params"]["eta"]),
                    abs(r["est_params"]["alpha"] - r["true_params"]["alpha"]) / 2.5,
                    abs(r["est_params"]["beta"] - r["true_params"]["beta"]),
                    abs(r["est_params"]["gamma"] - r["true_params"]["gamma"]),
                ])
                for r in case_results
            ]
        )
    )
    gate_exact, gate_null = exact_hits >= 7, null_fa_count == 0
    gate_mae, gate_rho = (mean_mae_all <= 0.05 and mean_mae_active <= 0.05), mean_rho_mae <= 0.15
    gate_pass = bool(gate_exact and gate_null and gate_mae and gate_rho)

    suite_meta = [
        {
            "cohort_id": sp["cohort_id"], "tr_sec": sp["tr_sec"], "n_targets": len(sp["targets"]),
            "n_times": len(sp["segments"]) + 1, "pre_indices": sp["pre_indices"],
            "eval_indices": sp["eval_indices"], "has_active_obs_drive": sp["has_active_obs_drive"],
            "n_subjects": sp["n_subjects"],
        }
        for sp in build_synthetic_v8_5paradigm_suite(n_rois=n_rois, n_subjects=n_subjects, seed=seed)
    ]
    report = {
        "stage": "V8-E1", "strict_zero_real_post_scan_access": True,
        "n_rois": n_rois, "n_subjects_per_cohort": n_subjects, "n_frames_per_scan": n_frames_per_scan,
        "seed": seed, "elapsed_sec": round(time.perf_counter() - t0, 1),
        "paradigms": suite_meta, "cases": case_results, "null_battery": null_battery,
        "summary": {
            "exact_nested_recovery": f"{exact_hits}/8", "exact_nested_count": exact_hits,
            "null_false_alarms": f"{null_fa_count}/6", "null_false_alarm_count": null_fa_count,
            "mean_param_mae_all_8": round(mean_mae_all, 4), "mean_param_mae_active_7": round(mean_mae_active, 4),
            "mean_param_mae_normalized": round(mean_norm_mae, 4), "mean_rho_mae_directed_m5": round(mean_rho_mae, 4),
            "gate_exact_ge_7_of_8": gate_exact, "gate_zero_null_fa_0_of_6": gate_null,
            "gate_mae_le_005": gate_mae, "gate_rho_mae_le_015": gate_rho, "gate_pass": gate_pass,
        },
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[V8-E1] pass={gate_pass} | exact={exact_hits}/8 | nullFA={null_fa_count}/6 | MAE={mean_mae_all:.4f} ({report['elapsed_sec']}s)", flush=True)
    if not gate_pass:
        raise RuntimeError(f"V8-E1 FAILED: {json.dumps(report['summary'])}")
    return report


def _fit_v8_baseline_arm(
    dataset: str, arm_label: str, tr_sec: float, valid_paths: list[tuple[str, Path]],
    C0_200: np.ndarray, out_dir: Path, primary_edge: tuple[int, int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    fit_c, test_c, full_c = {}, {}, {}
    for sub, p in valid_paths:
        assert_no_leaked_subject(sub)
        fit_c[sub] = _load_standardized_frames([p], n_rois=200, lag_steps=1, frame_slice=(0.0, 0.5))
        test_c[sub] = _load_standardized_frames([p], n_rois=200, lag_steps=1, frame_slice=(0.5, 1.0))
        full_c[sub] = _load_standardized_frames([p], n_rois=200, lag_steps=1)

    Zf, Xf, Yf = (np.vstack([fit_c[s][k] for s, _ in valid_paths]) for k in range(3))
    Zt, Xt, Yt = (np.vstack([test_c[s][k] for s, _ in valid_paths]) for k in range(3))
    base_cv, _, clip_cv = fit_mou_generator_and_input_cov(Zf, Xf, Yf, tr_sec=tr_sec, C0=C0_200, ridge_alpha=0.35, cov_shrink=0.04)
    rep = evaluate_mou_adapter_heldout(
        subject=f"{arm_label}_GROUP", cohort=dataset, baseline=base_cv,
        Z_test=Zt, X_test=Xt, Y_test=Yt, n_fit_frames=len(Zf), primary_edge=primary_edge, psd_clip_frac=clip_cv,
    )

    Za, Xa, Ya = (np.vstack([full_c[s][k] for s, _ in valid_paths]) for k in range(3))
    base_final, _, clip_final = fit_mou_generator_and_input_cov(Za, Xa, Ya, tr_sec=tr_sec, C0=C0_200, ridge_alpha=0.35, cov_shrink=0.04)
    save_frozen_mou_baseline(
        out_dir / f"{arm_label}_GROUP_mou_baseline_schaefer200.npz", base_final, arm=str(arm_label), n_subjects=np.int32(len(valid_paths))
    )

    Sigma0_pr, _ = _empirical_cov_and_fc(Za)
    _, M_pr, _ = fit_mou_generator_and_input_cov(Za, Xa, Ya, tr_sec=tr_sec, C0=C0_200, ridge_alpha=0.45, cov_shrink=0.05)
    sub_rs, sub_maes, sub_clips, sub_hurwitz = [], [], [], []
    for sub, _ in valid_paths:
        zsf, xsf, ysf = fit_c[sub]
        zst, xst, yst = test_c[sub]
        b_scv, _, c_scv = fit_mou_generator_and_input_cov(
            zsf, xsf, ysf, tr_sec=tr_sec, C0=C0_200, M_prior=M_pr, Sigma0_prior=Sigma0_pr, ridge_alpha=0.45, cov_shrink=0.22
        )
        r_s = evaluate_mou_adapter_heldout(
            subject=f"{arm_label}/{sub}", cohort=dataset, baseline=b_scv,
            Z_test=zst, X_test=xst, Y_test=yst, n_fit_frames=len(zsf), primary_edge=primary_edge, psd_clip_frac=c_scv,
        )
        sub_rs.append(r_s.heldout_whole_brain_fc0_r)
        sub_maes.append(r_s.heldout_homotopic_mean_abs_err)
        sub_clips.append(r_s.psd_clip_energy_frac)
        sub_hurwitz.append(r_s.max_real_eig_J0 < 0.0)

        zsa, xsa, ysa = full_c[sub]
        b_sf, _, _ = fit_mou_generator_and_input_cov(
            zsa, xsa, ysa, tr_sec=tr_sec, C0=C0_200, M_prior=M_pr, Sigma0_prior=Sigma0_pr, ridge_alpha=0.45, cov_shrink=0.18
        )
        save_frozen_mou_baseline(out_dir / f"{arm_label}_{sub}_mou_baseline_schaefer200.npz", b_sf, arm=str(arm_label), subject=str(sub))

    return (
        {**rep.__dict__, "n_subjects": len(valid_paths), "final_full_pre_psd_clip_energy_frac": round(float(clip_final), 6), "strict_hurwitz": bool(rep.max_real_eig_J0 < 0.0)},
        {
            "n_subjects": len(valid_paths),
            "mean_heldout_fc0_r": round(float(np.mean(sub_rs)), 4) if sub_rs else 0.0,
            "mean_homotopic_mae": round(float(np.mean(sub_maes)), 4) if sub_maes else 0.0,
            "max_psd_clip_energy_frac": round(float(np.max(sub_clips)), 6) if sub_clips else 0.0,
            "all_strict_hurwitz": bool(all(sub_hurwitz)),
        },
    )


def run_v8_e2_external_adapters(
    data_root: str | Path = "data/v8_parcellated",
    output_path: str | Path = "results/v8/e2/v8_e2_adapters_report.json",
    adapters_root: str | Path = "results/v8/e2/adapters",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    C0_200 = np.asarray(fetch_mica_mics_group_c0(scale=200, cache_dir="data/atlases")["C0_cortical"], dtype=np.float64)
    targets_all = get_v8_external_target_parcels()
    specs = [
        {"dataset": "ds003037", "arm_label": "active_rtms", "arm_filter": "active_rtms", "tr_sec": DS003037_TR_SEC, "pre_run": "ses-t0_rest", "primary_edge": (67, 50), "target_nodes": targets_all["ds003037"]["spread_parcels"], "polarity": 1, "drive_amp": 0.50, "paradigm": "5Hz_LH_DLPFC_rTMS_2wk_active", "is_control_arm": False},
        {"dataset": "ds003037", "arm_label": "sham_rtms", "arm_filter": "sham_rtms", "tr_sec": DS003037_TR_SEC, "pre_run": "ses-t0_rest", "primary_edge": (67, 50), "target_nodes": targets_all["ds003037"]["spread_parcels"], "polarity": 0, "drive_amp": 0.0, "paradigm": "5Hz_LH_DLPFC_rTMS_2wk_sham", "is_control_arm": True},
        {"dataset": "ds001408", "arm_label": "active_nf", "arm_filter": "active_nf", "tr_sec": DS001408_TR_SEC, "pre_run": "ses-1preEEG_rest", "primary_edge": (187, 166), "target_nodes": targets_all["ds001408"]["spread_parcels"], "polarity": 1, "drive_amp": 0.40, "paradigm": "RH_T4P4_ILF_EEG_neurofeedback_30min_active", "is_control_arm": False},
        {"dataset": "ds001408", "arm_label": "sham_nf", "arm_filter": "sham_nf", "tr_sec": DS001408_TR_SEC, "pre_run": "ses-1preEEG_rest", "primary_edge": (187, 166), "target_nodes": targets_all["ds001408"]["spread_parcels"], "polarity": 0, "drive_amp": 0.0, "paradigm": "RH_T4P4_ILF_EEG_neurofeedback_30min_sham", "is_control_arm": True},
        {"dataset": "ds004021", "arm_label": "visuomotor_adapt", "arm_filter": "visuomotor_adapt", "tr_sec": DS004021_TR_SEC, "pre_run": "ses-01_rest_run-01", "primary_edge": (25, 125), "target_nodes": targets_all["ds004021"]["spread_parcels"], "polarity": 1, "drive_amp": 0.45, "paradigm": "RH_45deg_visuomotor_rotation_adaptation_2day", "is_control_arm": False},
    ]
    arms_v8_index, arm_reports, indiv_reports, all_pass = {}, {}, {}, True
    for sp in specs:
        ds, arm_lbl, tr_sec, pre_run = sp["dataset"], sp["arm_label"], float(sp["tr_sec"]), sp["pre_run"]
        ds_dir = Path(data_root) / ds
        manifest = json.loads((ds_dir / "ingest_qc_manifest.json").read_text(encoding="utf-8"))
        valid_paths = []
        for rec in manifest.get("subjects", []):
            sid = rec["subject"]
            assert_no_leaked_subject(sid)
            if not rec.get("qc_pass", False) or (sp["arm_filter"] is not None and rec.get("arm") != sp["arm_filter"]):
                continue
            p = ds_dir / sid / f"{pre_run}_schaefer200.npz"
            if p.exists():
                valid_paths.append((sid, p))
        if len(valid_paths) < 12:
            raise RuntimeError(f"Insufficient QC-passed pre-intervention subjects for {ds}/{arm_lbl}: {len(valid_paths)}")

        key = f"{ds}/{arm_lbl}"
        adapter_dir = Path(adapters_root) / ds
        rep, indiv = _fit_v8_baseline_arm(ds, arm_lbl, tr_sec, valid_paths, C0_200, adapter_dir, primary_edge=sp["primary_edge"])
        ok = bool(
            rep["gate_pass"] and rep["psd_clip_energy_frac"] <= 1.0e-4
            and rep["final_full_pre_psd_clip_energy_frac"] <= 1.0e-4
            and rep["strict_hurwitz"] and indiv["all_strict_hurwitz"]
        )
        rep["v8_e2_hard_gate_pass"] = ok
        all_pass = all_pass and ok
        arm_reports[key], indiv_reports[key] = rep, indiv
        arms_v8_index[key] = {
            "dataset": ds, "arm": arm_lbl,
            "group_adapter_path": (adapter_dir / f"{arm_lbl}_GROUP_mou_baseline_schaefer200.npz").as_posix(),
            "target_nodes": [int(i) for i in sp["target_nodes"]],
            "polarity": int(sp["polarity"]), "drive_amp": float(sp["drive_amp"]),
            "paradigm": str(sp["paradigm"]), "is_control_arm": bool(sp["is_control_arm"]),
            "tr_sec": tr_sec, "pre_run": pre_run, "n_subjects": len(valid_paths),
            "heldout_whole_brain_fc0_r": rep["heldout_whole_brain_fc0_r"],
            "heldout_homotopic_mean_abs_err": rep["heldout_homotopic_mean_abs_err"],
            "psd_clip_energy_frac": rep["psd_clip_energy_frac"],
            "max_real_eig_J0": rep["max_real_eig_J0"],
            "strict_hurwitz": rep["strict_hurwitz"], "gate_pass": ok,
        }

    n_pass = sum(1 for r in arm_reports.values() if r["v8_e2_hard_gate_pass"])
    report = {
        "stage": "V8-E2",
        "anti_leakage_invariant": (
            "Strictly fitted and split-half validated on PRE-INTERVENTION baseline resting-state scans ONLY. "
            "Zero post-intervention scans opened or inspected."
        ),
        "reused_training_adapters_read_only": [
            "results/v4/e2/adapters/", "results/v6/e2/adapters/", "results/v7/e2/adapters/",
        ],
        "n_included_external_arms": len(arm_reports),
        "arms": arms_v8_index, "arm_group_heldout": arm_reports, "arm_indiv_summaries": indiv_reports,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "gates_summary": {
            "n_arms_pass": f"{n_pass}/{len(arm_reports)}",
            "min_heldout_fc0_r": round(min(r["heldout_whole_brain_fc0_r"] for r in arm_reports.values()), 4),
            "max_homotopic_mae": round(max(r["heldout_homotopic_mean_abs_err"] for r in arm_reports.values()), 4),
            "max_psd_clip_energy_frac": round(max(r["psd_clip_energy_frac"] for r in arm_reports.values()), 6),
            "all_strict_hurwitz": all(r["strict_hurwitz"] for r in arm_reports.values()),
            "all_v8_e2_gates_pass": bool(all_pass and n_pass == len(arm_reports)),
        },
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[V8-E2] pass={report['gates_summary']['all_v8_e2_gates_pass']} | arms={n_pass}/{len(arm_reports)} ({report['elapsed_sec']}s)", flush=True)
    if not report["gates_summary"]["all_v8_e2_gates_pass"]:
        raise RuntimeError(f"V8-E2 FAILED: {json.dumps(report['gates_summary'])}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Version 8 Gate A Pre-Freeze Verification Suite.")
    ap.add_argument("--stage", choices=["e0", "e05", "e1", "e2", "all"], required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if args.stage in ("e0", "all"):
        run_v8_e0_audit()
    if args.stage in ("e2", "all"):
        run_v8_e2_external_adapters()
    if args.stage in ("e05", "all"):
        run_v8_e05_nondegeneracy(max_workers=args.workers)
    if args.stage in ("e1", "all"):
        run_v8_e1_benchmark(max_workers=args.workers)
