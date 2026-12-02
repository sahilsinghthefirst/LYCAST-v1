from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import ttest_rel, wilcoxon

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from brain_rewire_v9.cohorts import V9AtlasBuildConfig, build_v9_internal_atlas
from brain_rewire_v9.experiments.gate_a import run_gate_a
from brain_rewire_v9.inversion import (
    V9CohortObservation,
    V9FastManifoldEngine,
    V9InversionConfig,
    V9NestedInverter,
    circuit_edge_masks,
)
from brain_rewire_v9.operator import (
    V9Baseline,
    V9OperatorConfig,
    V9Parameters,
    V9SegmentSpec,
    V9TwoStageSTCOperator,
    compute_linear_response_u_ext,
    drive_to_u_ext,
)


def _subject_twin_rollout_worker(
    task: tuple[
        int,
        V9Baseline,
        list[V9SegmentSpec],
        list[np.ndarray] | None,
        float,
        list[int],
        list[int],
        dict[str, Any],
        dict[str, Any],
        np.ndarray | None,
        bool,
        float,
        float,
    ]
) -> tuple[int, np.ndarray]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    idx, twin, segs_tmpl, obs_u, tr_sec, ev, pre, op_cfg_d, p_dict, b_stim, is_focal, kappa_0, res_damp = task
    op = V9TwoStageSTCOperator(V9OperatorConfig(**op_cfg_d), max_doubling_iters=24, tol=1.0e-10)
    if b_stim is not None and is_focal:
        u_sub, _ = compute_linear_response_u_ext(
            twin, b_stim, kappa_stim=kappa_0, resolvent_damping=res_damp
        )
        segs = [
            V9SegmentSpec(
                duration_days=s.duration_days,
                u_ext_active=u_sub if not s.is_zero_drive() else s.u_ext_active,
                mode=s.mode, pulse_days=s.pulse_days, cycle_days=s.cycle_days,
            )
            for s in segs_tmpl
        ]
    else:
        segs = segs_tmpl
    c_len = max(max(ev), max(pre)) + 1
    tr = op.rollout(
        twin, segs[: c_len - 1], V9Parameters(**p_dict),
        obs_u_ext=None if obs_u is None else obs_u[:c_len],
        sample_tr_sec=tr_sec, compute_lag_readouts=False,
    )
    triu = np.triu_indices(twin.n_rois, k=1)
    pred_dfc = (tr.FC0[ev].mean(axis=0) - tr.FC0[pre].mean(axis=0))[triu]
    return idx, pred_dfc


def _loio_heldout_worker(
    task: tuple[int, V9Baseline, list[V9SegmentSpec], list[np.ndarray] | None, float, list[int], list[int], dict[str, Any], dict[str, Any], dict[str, Any]]
) -> tuple[int, np.ndarray, np.ndarray, float]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    hold_i, base, segs, obs_u, tr_sec, ev, pre, op_cfg_d, p_m3_d, p_l2_d = task
    op = V9TwoStageSTCOperator(V9OperatorConfig(**op_cfg_d), max_doubling_iters=24, tol=1.0e-10)
    c_len = max(max(ev), max(pre)) + 1
    ou = None if obs_u is None else obs_u[:c_len]
    tr_m3 = op.rollout(base, segs[: c_len - 1], V9Parameters(**p_m3_d), obs_u_ext=ou, sample_tr_sec=tr_sec, compute_lag_readouts=False)
    tr_l2 = op.rollout_linear_two_rate(base, segs[: c_len - 1], V9Parameters(**p_l2_d), obs_u_ext=ou, sample_tr_sec=tr_sec, compute_lag_readouts=False)
    triu = np.triu_indices(base.n_rois, k=1)
    pm3 = (tr_m3.FC0[ev].mean(axis=0) - tr_m3.FC0[pre].mean(axis=0))[triu]
    pl2 = (tr_l2.FC0[ev].mean(axis=0) - tr_l2.FC0[pre].mean(axis=0))[triu]
    return hold_i, pm3, pl2, float(tr_m3.max_abs_c)


def _paired_stats(own: np.ndarray, ref: np.ndarray, lower_is_better: bool) -> dict[str, Any]:
    diff = own - ref
    mean_d = float(np.mean(diff))
    t_stat, p_t = ttest_rel(own, ref)
    try:
        _, p_w = wilcoxon(diff)
    except Exception:
        p_w = 1.0
    better_frac = float(np.mean(diff < 0.0) if lower_is_better else np.mean(diff > 0.0))
    ok_dir = (mean_d < 0.0) if lower_is_better else (mean_d > 0.0)
    return {
        "mean_own": round(float(np.mean(own)), 6),
        "mean_ref": round(float(np.mean(ref)), 6),
        "mean_diff_own_minus_ref": round(mean_d, 7),
        "own_better_frac": round(better_frac, 4),
        "paired_t_p": round(float(p_t), 5) if np.isfinite(p_t) else 1.0,
        "wilcoxon_p": round(float(p_w), 5) if np.isfinite(p_w) else 1.0,
        "significant_p05": bool(ok_dir and float(p_w) < 0.05),
    }


def _swap_perm_p(metric_mat: np.ndarray, lower_is_better: bool, n_perm: int = 5000, seed: int = 202695) -> float:
    n = metric_mat.shape[0]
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


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1.0e-12 or nb < 1.0e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_phase1_iteration(
    iter_idx: int,
    hypothesis: str,
    op_cfg: V9OperatorConfig,
    atlas_cfg: V9AtlasBuildConfig,
    n_workers: int = 16,
    n_perm: int = 250,
    run_gate_a_check: bool = True,
    out_dir: Path = Path("results/v9_dev"),
) -> dict[str, Any]:
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n================ PHASE I ITERATION {iter_idx}: {hypothesis} ================", flush=True)

    gate_a_rep = None
    if run_gate_a_check:
        gate_a_rep = run_gate_a(op_cfg, save_path=out_dir / f"iter{iter_idx}_gate_a.json", verbose=True)
        if not gate_a_rep["gate_a_all_pass"]:
            raise RuntimeError(f"Iteration {iter_idx} FAILED Gate A! Aborting empirical run.")

    atlas_bundle = build_v9_internal_atlas(atlas_cfg)
    active_arms: list[V9CohortObservation] = atlas_bundle["active_arms"]
    control_arms: list[V9CohortObservation] = atlas_bundle["control_arms"]
    rct_pairs: list[tuple[str, V9CohortObservation, V9CohortObservation]] = atlas_bundle["rct_pairs"]
    sleep_coh: V9CohortObservation = atlas_bundle["sleep_boundary"]
    n_arms = len(active_arms)
    assert n_arms == 14, f"Expected 14 internal active arms, got {n_arms}"

    inv_cfg = V9InversionConfig(n_workers=n_workers, max_nfev_per_start=24)
    op = V9TwoStageSTCOperator(op_cfg, max_doubling_iters=24, tol=1.0e-10)
    triu = np.triu_indices(200, k=1)

    engine = V9FastManifoldEngine(active_arms, op_cfg, inv_cfg, verbose=True)

    print("[Gate I-1] Running 14-arm & Leave-ds002766-Out certified inversions + N_perm=%d..." % n_perm, flush=True)
    full_idx = list(range(n_arms))
    no_cast_idx = [i for i, c in enumerate(active_arms) if c.cohort_id != "ds002766_cast"]
    perm_14 = engine.run_subject_cluster_permutations(full_idx, n_perm=n_perm, seed=202691 + iter_idx, verbose=True)
    perm_nocast = engine.run_subject_cluster_permutations(no_cast_idx, n_perm=n_perm, seed=202791 + iter_idx, verbose=True)

    m3_p14 = V9Parameters(**perm_14["observed_certified"]["M3_STC_Core"]["params"])
    lin_p14 = V9Parameters(**perm_14["observed_certified"]["M_Lin2R"]["params"])

    def _i1_suite_pass(pr: dict[str, Any]) -> bool:
        return bool(
            pr["d_ebic_m3_vs_rtm"] > 0.0
            and pr["d_ebic_m3_vs_m2"] > 0.0
            and pr["d_ebic_m3_vs_lin2r"] > 0.0
            and pr["perm_p_m3_vs_rtm"] < 0.01
            and pr["perm_p_m3_vs_m2"] < 0.01
            and pr["perm_p_m3_vs_lin2r"] < 0.01
        )

    gate_i1_pass = bool(_i1_suite_pass(perm_14) and _i1_suite_pass(perm_nocast))
    print(f"  -> Gate I-1 PASS = {gate_i1_pass}", flush=True)

    print("[Gate I-2] Running 14-fold Leave-One-Intervention-Out (LOIO)...", flush=True)
    t_loio = time.perf_counter()
    loio_rows: list[dict[str, Any]] = []
    loio_m3_params_by_cid: dict[str, V9Parameters] = {}
    loio_l2_params_by_cid: dict[str, V9Parameters] = {}
    op_cfg_d = op_cfg.model_dump()

    loio_tasks = []
    for hold_i in range(n_arms):
        coh = active_arms[hold_i]
        train_idx = [j for j in range(n_arms) if j != hold_i]
        fit_tr = engine.fit_subset_manifold_only(train_idx)
        p_m3_tr = fit_tr["models"]["M3_STC_Core"]["params"]
        p_l2_tr = fit_tr["models"]["M_Lin2R"]["params"]
        loio_m3_params_by_cid[coh.cohort_id] = p_m3_tr
        loio_l2_params_by_cid[coh.cohort_id] = p_l2_tr
        tr_sec = float(coh.baseline.tr_sec if coh.tr_sec is None else coh.tr_sec)
        loio_tasks.append((hold_i, coh.baseline, coh.segments, coh.obs_u_ext, tr_sec, coh.eval_indices, coh.pre_indices, op_cfg_d, p_m3_tr.model_dump(), p_l2_tr.model_dump()))

    heldout_preds: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
    with ProcessPoolExecutor(max_workers=min(n_workers, n_arms)) as ex:
        for hold_i, pm3, pl2, mxc in ex.map(_loio_heldout_worker, loio_tasks):
            heldout_preds[hold_i] = (pm3, pl2, mxc)

    for hold_i in range(n_arms):
        coh = active_arms[hold_i]
        p_m3_tr = loio_m3_params_by_cid[coh.cohort_id]
        ev, pre = coh.eval_indices, coh.pre_indices
        tr_frz = engine.ctx_full["frozen_trajs"][hold_i]
        frz_dfc = (tr_frz.FC0[ev].mean(axis=0) - tr_frz.FC0[pre].mean(axis=0))[triu]
        pm3_raw, pl2_raw, mxc = heldout_preds[hold_i]
        pred_m3 = pm3_raw - frz_dfc
        pred_l2 = pl2_raw - frz_dfc

        fc0_corr, _ = coh.get_rtm_corrected_fc0()
        obs_dfc_corr = (fc0_corr[ev].mean(axis=0) - fc0_corr[pre].mean(axis=0))[triu] - frz_dfc
        obs_dfc_raw = (coh.fc0_obs[ev].mean(axis=0) - coh.fc0_obs[pre].mean(axis=0))[triu] - frz_dfc

        im, cm = circuit_edge_masks(200, triu, coh.get_active_nodes())
        tgt_m = im | cm

        mse_rtm_wb = float(np.mean(obs_dfc_corr**2))
        mse_m3_wb = float(np.mean((obs_dfc_corr - pred_m3) ** 2))
        mse_l2_wb = float(np.mean((obs_dfc_corr - pred_l2) ** 2))

        mse_rtm_tg = float(np.mean(obs_dfc_corr[tgt_m] ** 2))
        mse_m3_tg = float(np.mean((obs_dfc_corr[tgt_m] - pred_m3[tgt_m]) ** 2))
        mse_l2_tg = float(np.mean((obs_dfc_corr[tgt_m] - pred_l2[tgt_m]) ** 2))

        pct_vs_rtm_tg = 100.0 * (mse_rtm_tg - mse_m3_tg) / max(mse_rtm_tg, 1.0e-12)
        pct_vs_l2_tg = 100.0 * (mse_l2_tg - mse_m3_tg) / max(mse_l2_tg, 1.0e-12)

        loio_rows.append({
            "held_out_arm": coh.cohort_id,
            "train_m3_params": {k: round(float(getattr(p_m3_tr, k)), 3) for k in ("eta", "alpha", "gamma")},
            "raw_wb_mse": round(float(np.mean(obs_dfc_raw**2)), 6),
            "rtm_wb_mse": round(mse_rtm_wb, 6),
            "m3_wb_mse": round(mse_m3_wb, 6),
            "lin2r_wb_mse": round(mse_l2_wb, 6),
            "rtm_tgt_mse": round(mse_rtm_tg, 6),
            "m3_tgt_mse": round(mse_m3_tg, 6),
            "lin2r_tgt_mse": round(mse_l2_tg, 6),
            "m3_vs_rtm_tgt_ratio": round(mse_m3_tg / max(mse_rtm_tg, 1.0e-12), 4),
            "m3_vs_rtm_wb_ratio": round(mse_m3_wb / max(mse_rtm_wb, 1.0e-12), 4),
            "m3_pct_gain_vs_rtm_tgt": round(pct_vs_rtm_tg, 3),
            "m3_pct_gain_vs_lin2r_tgt": round(pct_vs_l2_tg, 3),
            "m3_beats_rtm_tgt": bool(mse_m3_tg < mse_rtm_tg),
            "m3_beats_lin2r_tgt": bool(mse_m3_tg < mse_l2_tg),
            "cos_wb": round(_cosine(pred_m3, obs_dfc_corr), 4),
            "cos_tgt": round(_cosine(pred_m3[tgt_m], obs_dfc_corr[tgt_m]), 4),
            "max_abs_c": round(mxc, 4),
        })

    row_7022 = next(r for r in loio_rows if r["held_out_arm"] == "ds007022_training")
    bound_7022_ok = bool(row_7022["m3_vs_rtm_tgt_ratio"] < 1.25 and row_7022["m3_vs_rtm_wb_ratio"] < 1.25)
    n_beat_rtm_tg = sum(int(r["m3_beats_rtm_tgt"]) for r in loio_rows)
    n_beat_l2_tg = sum(int(r["m3_beats_lin2r_tgt"]) for r in loio_rows)
    med_gain_rtm_tg = float(np.median([r["m3_pct_gain_vs_rtm_tgt"] for r in loio_rows]))
    med_gain_l2_tg = float(np.median([r["m3_pct_gain_vs_lin2r_tgt"] for r in loio_rows]))
    gate_i2_pass = bool(
        bound_7022_ok
        and n_beat_rtm_tg >= 10
        and n_beat_l2_tg >= 10
        and med_gain_rtm_tg > 0.0
        and med_gain_l2_tg > 0.0
    )
    print(
        f"  -> Gate I-2 PASS = {gate_i2_pass} ({time.perf_counter()-t_loio:.1f}s) | 7022_ratio(tgt/wb)={row_7022['m3_vs_rtm_tgt_ratio']:.3f}/{row_7022['m3_vs_rtm_wb_ratio']:.3f} | "
        f"beats_RTM={n_beat_rtm_tg}/14 (med={med_gain_rtm_tg:+.2f}%) | beats_Lin2R={n_beat_l2_tg}/14 (med={med_gain_l2_tg:+.2f}%)",
        flush=True,
    )

    print("[Gate I-3] Running 6 internal control/sham arms + 4 internal RCT Active-vs-Sham DiD pairs...", flush=True)
    ctrl_engine = V9FastManifoldEngine(control_arms, op_cfg, inv_cfg, verbose=False, include_lin2r=False)
    ctrl_rows: list[dict[str, Any]] = []
    n_syn_fa = 0
    for ci, ctrl in enumerate(control_arms):
        cf = ctrl_engine.fit_subset_certified([ci])
        win = cf["winner_ebic"]
        syn_fa = win in ("M2_Fast_Tag", "M3_STC_Core", "M4_Unified_Sym_STC", "M5_Unified_Directed_STC")
        n_syn_fa += int(syn_fa)
        ctrl_rows.append({
            "control_arm": ctrl.cohort_id,
            "n_subjects": int(ctrl.subject_fc0_obs.shape[0]),
            "winner_ebic": win,
            "synaptic_fa": bool(syn_fa),
            "d_ebic_m1_vs_rtm": round(cf["models"]["M1_Gain_Only"]["delta_ebic_vs_rtm"], 3),
            "d_ebic_m2_vs_rtm": round(cf["models"]["M2_Fast_Tag"]["delta_ebic_vs_rtm"], 3),
            "d_ebic_m3_vs_rtm": round(cf["models"]["M3_STC_Core"]["delta_ebic_vs_rtm"], 3),
        })

    rct_rows: list[dict[str, Any]] = []
    did_obs_pool, did_pred_pool = [], []
    for rct_name, act_coh, shm_coh in rct_pairs:
        p_use = loio_m3_params_by_cid.get(act_coh.cohort_id, m3_p14)
        ev, pre = act_coh.eval_indices, act_coh.pre_indices
        c_len = max(max(ev), max(pre)) + 1
        tr_sec = act_coh.baseline.tr_sec if act_coh.tr_sec is None else act_coh.tr_sec
        tr_act = op.rollout(act_coh.baseline, act_coh.segments[: c_len - 1], p_use, sample_tr_sec=tr_sec, compute_lag_readouts=False)
        pred_did = (tr_act.FC0[ev].mean(axis=0) - tr_act.FC0[pre].mean(axis=0))[triu]

        fc_a_corr, _ = act_coh.get_rtm_corrected_fc0()
        fc_s_corr, _ = shm_coh.get_rtm_corrected_fc0()
        obs_a = (fc_a_corr[ev].mean(axis=0) - fc_a_corr[pre].mean(axis=0))[triu]
        obs_s = (fc_s_corr[shm_coh.eval_indices].mean(axis=0) - fc_s_corr[shm_coh.pre_indices].mean(axis=0))[triu]
        obs_did = obs_a - obs_s

        im, cm = circuit_edge_masks(200, triu, act_coh.get_active_nodes())
        tgt_m = im | cm
        mse0_tg = float(np.mean(obs_did[tgt_m] ** 2))
        mse1_tg = float(np.mean((obs_did[tgt_m] - pred_did[tgt_m]) ** 2))
        cos_tg = _cosine(pred_did[tgt_m], obs_did[tgt_m])
        cos_wb = _cosine(pred_did, obs_did)
        did_obs_pool.append(obs_did[tgt_m])
        did_pred_pool.append(pred_did[tgt_m])
        rct_rows.append({
            "rct": rct_name,
            "cos_wb_did": round(cos_wb, 4),
            "cos_tgt_did": round(cos_tg, 4),
            "did_tgt_mse_null": round(mse0_tg, 6),
            "did_tgt_mse_m3": round(mse1_tg, 6),
            "did_tgt_pct_gain": round(100.0 * (mse0_tg - mse1_tg) / max(mse0_tg, 1.0e-12), 3),
        })

    pooled_did_obs = np.concatenate(did_obs_pool)
    pooled_did_pred = np.concatenate(did_pred_pool)
    pooled_did_cos = _cosine(pooled_did_pred, pooled_did_obs)
    pooled_did_mse0 = float(np.mean(pooled_did_obs**2))
    pooled_did_mse1 = float(np.mean((pooled_did_obs - pooled_did_pred) ** 2))
    pooled_did_gain_pct = 100.0 * (pooled_did_mse0 - pooled_did_mse1) / max(pooled_did_mse0, 1.0e-12)
    n_rct_pos_gain = sum(int(r["did_tgt_pct_gain"] > 0.0) for r in rct_rows)
    gate_i3_pass = bool(n_syn_fa == 0 and pooled_did_cos > 0.0 and pooled_did_gain_pct > 0.0)
    print(
        f"  -> Gate I-3 PASS = {gate_i3_pass} | Controls FA={n_syn_fa}/6 | "
        f"Pooled RCT DiD cos={pooled_did_cos:+.4f}, Tgt gain={pooled_did_gain_pct:+.2f}% ({n_rct_pos_gain}/{len(rct_rows)} RCTs > 0)",
        flush=True,
    )

    print("[Gate I-4] Running Baseline-Swap Personalization across all multi-subject internal active arms...", flush=True)
    op_cfg_d = op_cfg.model_dump()
    per_arm_pers: dict[str, Any] = {}
    p_own_wb, p_swp_wb, p_grp_wb = [], [], []
    p_own_tg, p_swp_tg, p_grp_tg = [], [], []
    p_own_cs, p_swp_cs, p_grp_cs = [], [], []

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for coh in active_arms:
            n_s = int(coh.subject_fc0_obs.shape[0])
            if n_s < 5:
                continue
            p_loio = loio_m3_params_by_cid[coh.cohort_id]
            ev, pre = list(coh.eval_indices), list(coh.pre_indices)
            tr_sec = float(coh.baseline.tr_sec if coh.tr_sec is None else coh.tr_sec)
            im, cm = circuit_edge_masks(200, triu, coh.get_active_nodes())
            tgt_m = im | cm

            _, sfc_corr = coh.get_rtm_corrected_fc0()
            obs_mat = (sfc_corr[:, ev].mean(axis=1) - sfc_corr[:, pre].mean(axis=1))[:, triu[0], triu[1]]

            c_len = max(max(ev), max(pre)) + 1
            tr_g = op.rollout(
                coh.baseline, coh.segments[: c_len - 1], p_loio,
                obs_u_ext=None if coh.obs_u_ext is None else coh.obs_u_ext[:c_len],
                sample_tr_sec=tr_sec, compute_lag_readouts=False,
            )
            pred_grp = (tr_g.FC0[ev].mean(axis=0) - tr_g.FC0[pre].mean(axis=0))[triu]

            tasks = [
                (
                    s, coh.subject_eb_twins[s], coh.segments, coh.obs_u_ext, tr_sec, ev, pre,
                    op_cfg_d, p_loio.model_dump(), coh.b_stim_signed, coh.is_focal_neuromod,
                    coh.kappa_0, atlas_cfg.focal_resolvent_damping,
                )
                for s in range(n_s)
            ]
            pred_mat = np.empty_like(obs_mat)
            for fut in as_completed([ex.submit(_subject_twin_rollout_worker, tk) for tk in tasks]):
                si, pv = fut.result()
                pred_mat[si] = pv

            wb_mat = np.empty((n_s, n_s), dtype=np.float64)
            tg_mat = np.empty((n_s, n_s), dtype=np.float64)
            cs_mat = np.empty((n_s, n_s), dtype=np.float64)
            for s in range(n_s):
                diff = obs_mat[s][None, :] - pred_mat
                wb_mat[s] = np.mean(diff**2, axis=1)
                tg_mat[s] = np.mean(diff[:, tgt_m] ** 2, axis=1)
                o_n = float(np.linalg.norm(obs_mat[s]))
                p_n = np.linalg.norm(pred_mat, axis=1)
                cs_mat[s] = (pred_mat @ obs_mat[s]) / np.maximum(o_n * p_n, 1.0e-12)

            off_m = ~np.eye(n_s, dtype=bool)
            own_wb = np.diag(wb_mat)
            swp_wb = np.array([wb_mat[s, off_m[s]].mean() for s in range(n_s)])
            grp_wb = np.mean((obs_mat - pred_grp[None, :]) ** 2, axis=1)

            own_tg = np.diag(tg_mat)
            swp_tg = np.array([tg_mat[s, off_m[s]].mean() for s in range(n_s)])
            grp_tg = np.mean((obs_mat[:, tgt_m] - pred_grp[None, tgt_m]) ** 2, axis=1)

            own_cs = np.diag(cs_mat)
            swp_cs = np.array([cs_mat[s, off_m[s]].mean() for s in range(n_s)])
            grp_cs = (obs_mat @ pred_grp) / np.maximum(np.linalg.norm(obs_mat, axis=1) * max(float(np.linalg.norm(pred_grp)), 1.0e-12), 1.0e-12)

            per_arm_pers[coh.cohort_id] = {
                "n_subjects": n_s,
                "wb_own_vs_swp": {**_paired_stats(own_wb, swp_wb, True), "perm_p": _swap_perm_p(wb_mat, True, n_perm=2000)},
                "wb_own_vs_grp": _paired_stats(own_wb, grp_wb, True),
                "tgt_own_vs_swp": {**_paired_stats(own_tg, swp_tg, True), "perm_p": _swap_perm_p(tg_mat, True, n_perm=2000)},
                "tgt_own_vs_grp": _paired_stats(own_tg, grp_tg, True),
                "cos_own_vs_swp": {**_paired_stats(own_cs, swp_cs, False), "perm_p": _swap_perm_p(cs_mat, False, n_perm=2000)},
                "cos_own_vs_grp": _paired_stats(own_cs, grp_cs, False),
            }
            p_own_wb.append(own_wb); p_swp_wb.append(swp_wb); p_grp_wb.append(grp_wb)
            p_own_tg.append(own_tg); p_swp_tg.append(swp_tg); p_grp_tg.append(grp_tg)
            p_own_cs.append(own_cs); p_swp_cs.append(swp_cs); p_grp_cs.append(grp_cs)

    pooled_pers = {
        "n_subject_arm_obs": int(sum(len(x) for x in p_own_wb)),
        "wb_own_vs_swp": _paired_stats(np.concatenate(p_own_wb), np.concatenate(p_swp_wb), True),
        "wb_own_vs_grp": _paired_stats(np.concatenate(p_own_wb), np.concatenate(p_grp_wb), True),
        "tgt_own_vs_swp": _paired_stats(np.concatenate(p_own_tg), np.concatenate(p_swp_tg), True),
        "tgt_own_vs_grp": _paired_stats(np.concatenate(p_own_tg), np.concatenate(p_grp_tg), True),
        "cos_own_vs_swp": _paired_stats(np.concatenate(p_own_cs), np.concatenate(p_swp_cs), False),
        "cos_own_vs_grp": _paired_stats(np.concatenate(p_own_cs), np.concatenate(p_grp_cs), False),
    }
    gate_i4_pass = bool(
        pooled_pers["n_subject_arm_obs"] >= 200
        and pooled_pers["wb_own_vs_swp"]["significant_p05"]
        and pooled_pers["wb_own_vs_grp"]["significant_p05"]
        and pooled_pers["tgt_own_vs_swp"]["significant_p05"]
        and pooled_pers["tgt_own_vs_grp"]["significant_p05"]
        and pooled_pers["cos_own_vs_swp"]["significant_p05"]
        and pooled_pers["cos_own_vs_grp"]["significant_p05"]
    )
    print(
        f"  -> Gate I-4 PASS = {gate_i4_pass} (n={pooled_pers['n_subject_arm_obs']}) | "
        f"WB(vsSwp p={pooled_pers['wb_own_vs_swp']['wilcoxon_p']}, vsGrp p={pooled_pers['wb_own_vs_grp']['wilcoxon_p']}) | "
        f"Tgt(vsSwp p={pooled_pers['tgt_own_vs_swp']['wilcoxon_p']}, vsGrp p={pooled_pers['tgt_own_vs_grp']['wilcoxon_p']}) | "
        f"Cos(vsSwp p={pooled_pers['cos_own_vs_swp']['wilcoxon_p']}, vsGrp p={pooled_pers['cos_own_vs_grp']['wilcoxon_p']})",
        flush=True,
    )

    tr_slp = op.rollout(sleep_coh.baseline, sleep_coh.segments, m3_p14, obs_u_ext=sleep_coh.obs_u_ext, sample_tr_sec=sleep_coh.tr_sec, compute_lag_readouts=False)
    tr_slp_frz = op.rollout(sleep_coh.baseline, sleep_coh.segments, V9Parameters(eta=0, alpha=0, beta=0, gamma=0, rho=0.5), obs_u_ext=sleep_coh.obs_u_ext, sample_tr_sec=sleep_coh.tr_sec, compute_lag_readouts=False)
    slp_corr, _ = sleep_coh.get_rtm_corrected_fc0()
    slp_obs = (slp_corr[1] - slp_corr[0])[triu]
    slp_pred = (tr_slp.FC0[1] - tr_slp.FC0[0])[triu]
    slp_diag = {
        "cohort_id": sleep_coh.cohort_id,
        "duration_hours": 3.0,
        "rtm_wb_mse": round(float(np.mean(slp_obs**2)), 6),
        "m3_wb_mse": round(float(np.mean((slp_obs - slp_pred) ** 2)), 6),
        "cos_wb": round(_cosine(slp_pred, slp_obs), 4),
    }

    all_pass = bool(
        (gate_a_rep["gate_a_all_pass"] if gate_a_rep is not None else True)
        and gate_i1_pass
        and gate_i2_pass
        and gate_i3_pass
        and gate_i4_pass
    )
    elapsed = round(time.perf_counter() - t_start, 1)

    report = {
        "iteration": iter_idx,
        "hypothesis": hypothesis,
        "elapsed_sec": elapsed,
        "all_internal_gates_pass": all_pass,
        "op_config": op_cfg.model_dump(),
        "atlas_config": {
            "kappa_0": atlas_cfg.kappa_0,
            "structural_floor_eps": atlas_cfg.structural_floor_eps,
            "c_norm": atlas_cfg.c_norm,
            "rtm_target": atlas_cfg.rtm_target,
            "eb_shrinkage_power": atlas_cfg.eb_shrinkage_power,
            "spectral_parity": atlas_cfg.spectral_parity,
            "focal_resolvent_damping": atlas_cfg.focal_resolvent_damping,
            "use_ds005598_task_map": atlas_cfg.use_ds005598_task_map,
        },
        "rtm_calibration": atlas_bundle["rtm_calibration"],
        "gate_summary": {
            "gate_a": gate_a_rep["gate_a_all_pass"] if gate_a_rep is not None else True,
            "gate_i1": gate_i1_pass,
            "gate_i2": gate_i2_pass,
            "gate_i3": gate_i3_pass,
            "gate_i4": gate_i4_pass,
        },
        "gate_i1": {"atlas_14arm": perm_14, "leave_ds002766_out_13arm": perm_nocast},
        "gate_i2": {
            "ds007022_bounded_lt_1p25": bound_7022_ok,
            "n_folds_beat_rtm_tgt": f"{n_beat_rtm_tg}/14",
            "n_folds_beat_lin2r_tgt": f"{n_beat_l2_tg}/14",
            "median_pct_gain_vs_rtm_tgt": round(med_gain_rtm_tg, 3),
            "median_pct_gain_vs_lin2r_tgt": round(med_gain_l2_tg, 3),
            "folds": loio_rows,
        },
        "gate_i3": {
            "control_synaptic_fa": f"{n_syn_fa}/6",
            "controls": ctrl_rows,
            "rct_pooled_did_cos_tgt": round(pooled_did_cos, 4),
            "rct_pooled_did_tgt_pct_gain": round(pooled_did_gain_pct, 3),
            "rcts": rct_rows,
        },
        "gate_i4": {"pooled": pooled_pers, "per_arm": per_arm_pers},
        "sleep_3h_boundary": slp_diag,
    }
    rep_path = out_dir / f"iter{iter_idx}_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _append_dev_log(out_dir / "V9_DEV_LOG.md", report)
    print(f"================ ITER {iter_idx} COMPLETE in {elapsed}s | ALL_PASS={all_pass} -> {rep_path} ================\n", flush=True)
    return report


def _append_dev_log(log_path: Path, rep: dict[str, Any]) -> None:
    if not log_path.exists():
        log_path.write_text(
            "# Brain Rewire V9 (`LYCAST v9.0`) — Phase I Scientific Development Log\n\n"
            "Strictly internal Phase I corpus (14 active arms + 6 controls + 3h sleep; ZERO Phase II external access).\n\n",
            encoding="utf-8",
        )
    gs = rep["gate_summary"]
    p14 = rep["gate_i1"]["atlas_14arm"]
    pnc = rep["gate_i1"]["leave_ds002766_out_13arm"]
    g2 = rep["gate_i2"]
    g3 = rep["gate_i3"]
    g4 = rep["gate_i4"]["pooled"]
    m3_14 = p14["observed_certified"]["M3_STC_Core"]["params"]
    block = [
        f"## Iteration {rep['iteration']} — {rep['hypothesis']}",
        f"- **Elapsed:** `{rep['elapsed_sec']} s` | **All Gates Pass:** `{rep['all_internal_gates_pass']}` "
        f"(A=`{gs['gate_a']}`, I-1=`{gs['gate_i1']}`, I-2=`{gs['gate_i2']}`, I-3=`{gs['gate_i3']}`, I-4=`{gs['gate_i4']}`)",
        f"- **Config:** coupling=`{rep['op_config']['coupling_mode']}` (hw=`{rep['op_config']['hybrid_additive_weight']}`, "
        f"bcm=`{rep['op_config'].get('bcm_mode', 'poly')}`, noise_inv_sw=`{rep['op_config'].get('noise_invariant_sw', False)}`), "
        f"`C_b={rep['op_config']['capture_bound_cb']}`, "
        f"`kappa_0={rep['atlas_config']['kappa_0']}`, `c_norm={rep['atlas_config']['c_norm']}`, "
        f"`gate_bcm_by_drive={rep['op_config']['gate_bcm_by_drive']}`, `rtm_target={rep['atlas_config']['rtm_target']}` "
        f"(`gamma_RTM={rep['rtm_calibration']['gamma_rtm_used']}`), `eb_pow={rep['atlas_config']['eb_shrinkage_power']}`, "
        f"`ds005598_task_map={rep['atlas_config']['use_ds005598_task_map']}`",
        f"- **14-Arm `M3_STC_Core` Params:** `eta={m3_14['eta']:.3f}, alpha={m3_14['alpha']:.3f}, gamma={m3_14['gamma']:.3f}`",
        f"- **Gate I-1 (14-arm):** `dEBIC(M3-RTM)={p14['d_ebic_m3_vs_rtm']:+.2f}` (p=`{p14['perm_p_m3_vs_rtm']}`), "
        f"`dEBIC(M3-M2)={p14['d_ebic_m3_vs_m2']:+.2f}` (p=`{p14['perm_p_m3_vs_m2']}`), "
        f"`dEBIC(M3-Lin2R)={p14['d_ebic_m3_vs_lin2r']:+.2f}` (p=`{p14['perm_p_m3_vs_lin2r']}`)",
        f"- **Gate I-1 (Leave-`ds002766`-Out):** `dEBIC(M3-RTM)={pnc['d_ebic_m3_vs_rtm']:+.2f}` (p=`{pnc['perm_p_m3_vs_rtm']}`), "
        f"`dEBIC(M3-M2)={pnc['d_ebic_m3_vs_m2']:+.2f}` (p=`{pnc['perm_p_m3_vs_m2']}`), "
        f"`dEBIC(M3-Lin2R)={pnc['d_ebic_m3_vs_lin2r']:+.2f}` (p=`{pnc['perm_p_m3_vs_lin2r']}`)",
        f"- **Gate I-2 (14-Fold LOIO):** `ds007022` bounded=`{g2['ds007022_bounded_lt_1p25']}`, "
        f"beats `M0_RTM`=`{g2['n_folds_beat_rtm_tgt']}` (med=`{g2['median_pct_gain_vs_rtm_tgt']:+.2f}%`), "
        f"beats `M_Lin2R`=`{g2['n_folds_beat_lin2r_tgt']}` (med=`{g2['median_pct_gain_vs_lin2r_tgt']:+.2f}%`)",
        f"- **Gate I-3 (Controls & RCT DiD):** Control Synaptic FA=`{g3['control_synaptic_fa']}`, "
        f"Pooled RCT DiD Tgt cos=`{g3['rct_pooled_did_cos_tgt']:+.4f}`, Tgt MSE gain=`{g3['rct_pooled_did_tgt_pct_gain']:+.2f}%`",
        f"- **Gate I-4 (Personalization, n={g4['n_subject_arm_obs']}):** "
        f"WB(vsSwp diff=`{g4['wb_own_vs_swp']['mean_diff_own_minus_ref']:+.2e}` p=`{g4['wb_own_vs_swp']['wilcoxon_p']}`, "
        f"vsGrp diff=`{g4['wb_own_vs_grp']['mean_diff_own_minus_ref']:+.2e}` p=`{g4['wb_own_vs_grp']['wilcoxon_p']}`), "
        f"Tgt(vsSwp p=`{g4['tgt_own_vs_swp']['wilcoxon_p']}`, vsGrp p=`{g4['tgt_own_vs_grp']['wilcoxon_p']}`), "
        f"Cos(vsSwp diff=`{g4['cos_own_vs_swp']['mean_diff_own_minus_ref']:+.4f}` p=`{g4['cos_own_vs_swp']['wilcoxon_p']}`, "
        f"vsGrp diff=`{g4['cos_own_vs_grp']['mean_diff_own_minus_ref']:+.4f}` p=`{g4['cos_own_vs_grp']['wilcoxon_p']}`)",
        f"- **3h Sleep Boundary (`ds000201`):** `rtm_wb_mse={rep['sleep_3h_boundary']['rtm_wb_mse']}`, "
        f"`m3_wb_mse={rep['sleep_3h_boundary']['m3_wb_mse']}`, `cos_wb={rep['sleep_3h_boundary']['cos_wb']}`",
        "",
    ]
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(block) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iter", type=int, default=1)
    parser.add_argument("--hypothesis", type=str, default="Baseline V9 first-principles additive + soft-bounded C_b=0.65 + EB twins + LOO-cohort M0_RTM")
    parser.add_argument("--coupling", type=str, default="additive")
    parser.add_argument("--hybrid-weight", type=float, default=0.50)
    parser.add_argument("--noise-invariant-sw", action="store_true")
    parser.add_argument("--bcm-mode", type=str, default="poly")
    parser.add_argument("--cb", type=float, default=0.65)
    parser.add_argument("--delta-bound", type=float, default=1.50)
    parser.add_argument("--max-days-per-macro", type=float, default=14.0)
    parser.add_argument("--c-norm", type=float, default=0.0)
    parser.add_argument("--gate-bcm", action="store_true")
    parser.add_argument("--rtm-target", type=str, default="loo_cohort")
    parser.add_argument("--eb-power", type=float, default=1.0)
    parser.add_argument("--spectral-parity", action="store_true")
    parser.add_argument("--focal-resolvent-damping", type=float, default=0.0)
    parser.add_argument("--task-map", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--n-perm", type=int, default=250)
    parser.add_argument("--skip-gate-a", action="store_true")
    args = parser.parse_args()

    op_cfg = V9OperatorConfig(
        coupling_mode=args.coupling,
        hybrid_additive_weight=args.hybrid_weight,
        noise_invariant_sw=args.noise_invariant_sw,
        bcm_mode=args.bcm_mode,
        capture_bound_cb=args.cb,
        delta_bound=args.delta_bound,
        max_days_per_macro=args.max_days_per_macro,
        gate_bcm_by_drive=args.gate_bcm,
    )
    atlas_cfg = V9AtlasBuildConfig(
        c_norm=args.c_norm,
        rtm_target=args.rtm_target,
        eb_shrinkage_power=args.eb_power,
        spectral_parity=args.spectral_parity,
        focal_resolvent_damping=args.focal_resolvent_damping,
        use_ds005598_task_map=args.task_map,
    )
    run_phase1_iteration(
        iter_idx=args.iter,
        hypothesis=args.hypothesis,
        op_cfg=op_cfg,
        atlas_cfg=atlas_cfg,
        n_workers=args.workers,
        n_perm=args.n_perm,
        run_gate_a_check=not args.skip_gate_a,
    )
