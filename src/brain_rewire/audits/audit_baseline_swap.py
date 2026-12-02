from __future__ import annotations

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

from brain_rewire.data.adapters import MOUBaseline, load_frozen_mou_baseline
from brain_rewire.data.atlas import (
    DS005598_TR_SEC,
    DS006693_TR_SEC,
    DS008064_TR_SEC,
    VolumetricSchaefer200Atlas,
    get_ds006693_arm_parcels,
    get_v7_external_target_parcels,
)
from brain_rewire.experiments.cohorts import (
    build_v8_ds001408_cohorts,
    build_v8_ds003037_cohorts,
    build_v8_ds004021_cohort,
    build_v8_ds005598_cohort,
    build_v8_ds006693_cohort,
    build_v8_joint11_extra_focal,
)
from brain_rewire.experiments.gate_b import PREREG_V8_OP_CFG
from brain_rewire.stc.inversion import V8CohortObservation, _circuit_edge_masks
from brain_rewire.stc.operator import (
    V8Parameters,
    V8SegmentSpec,
    V8TwoStageSTCOperator,
    compute_linear_response_u_ext,
)


def _subject_adapter_paths(
    cohort_key: str, atlas: VolumetricSchaefer200Atlas
) -> tuple[V8CohortObservation, list[Path], np.ndarray | None, float]:
    e2 = json.loads(Path("results/v8/e2/v8_e2_adapters_report.json").read_text(encoding="utf-8"))
    if cohort_key in ("ds005598_reward_motor", "ds005598_visuomotor_rot"):
        paradigm = "reward_motor" if "reward" in cohort_key else "visuomotor_rot"
        coh = build_v8_ds005598_cohort(paradigm=paradigm, atlas=atlas)
        root, ad_root = Path("data/v6_parcellated/ds005598"), Path("results/v6/e2/adapters/ds005598")
        man = json.loads((root / "manifest_ds005598.json").read_text(encoding="utf-8"))
        pre_r, post_r = ("ses-01_RLbaseline", "ses-01_RLlearning") if paradigm == "reward_motor" else ("ses-02_rightbaseline", "ses-02_rightlearning")
        ads = [
            ad_root / f"{paradigm}_{r['subject']}_mou_baseline_schaefer200.npz"
            for r in man["subjects"]
            if r.get("qc_pass")
            and (root / r["subject"] / f"{pre_r}_schaefer200.npz").exists()
            and (root / r["subject"] / f"{post_r}_schaefer200.npz").exists()
            and (ad_root / f"{paradigm}_{r['subject']}_mou_baseline_schaefer200.npz").exists()
        ]
        return coh, ads, None, 0.0

    if cohort_key in ("ds006693_aOFC_cTBS", "ds006693_pOFC_cTBS"):
        arm = "aOFC" if "aOFC" in cohort_key else "pOFC"
        coh = build_v8_ds006693_cohort(arm=arm, condition="active_ctbs", stim_mode="linresp", atlas=atlas)
        root, ad_root = Path("data/v6_parcellated/ds006693"), Path("results/v6/e2/adapters/ds006693")
        man = json.loads((root / "manifest_ds006693.json").read_text(encoding="utf-8"))
        ads = []
        for r in man["subjects"]:
            if not r.get("qc_pass") or r.get("group") != arm:
                continue
            sub = r["subject"]
            p_d0 = root / sub / "ses-D0_schaefer200.npz"
            ad_p = ad_root / f"{sub}_mou_baseline_schaefer200.npz"
            post_p = [
                root / sub / f"{ses}_schaefer200.npz"
                for ses, si in r.get("sessions", {}).items()
                if si.get("role") in ("active_CS_D1", "active_SC_D2") and (root / sub / f"{ses}_schaefer200.npz").exists()
            ]
            if p_d0.exists() and ad_p.exists() and post_p:
                ads.append(ad_p)
        b_stim = np.zeros(200, dtype=np.float64)
        b_stim[get_ds006693_arm_parcels(atlas)[arm]["tms_spread_parcels"]] = -1.0
        return coh, ads, b_stim, 0.55

    if cohort_key == "ds008064_trd_rtms":
        ex4, recs = build_v8_joint11_extra_focal(stim_mode="linresp", atlas=atlas)
        b_stim = np.zeros(200, dtype=np.float64)
        b_stim[list(get_v7_external_target_parcels(atlas)["ds008064"]["spread_parcels"])] = +1.0
        return ex4[0], [Path(r["adapter_path"]) for r in recs], b_stim, 0.50

    if cohort_key == "ds003037_active_rtms":
        coh, recs = build_v8_ds003037_cohorts("linresp")["active_rtms"]
        b_stim = np.zeros(200, dtype=np.float64)
        b_stim[[int(x) for x in e2["arms"]["ds003037/active_rtms"]["target_nodes"]]] = +1.0
        return coh, [Path(r["adapter_path"]) for r in recs], b_stim, 0.50

    if cohort_key == "ds001408_active_nf":
        coh, recs = build_v8_ds001408_cohorts("linresp")["active_nf"]
        b_stim = np.zeros(200, dtype=np.float64)
        b_stim[[int(x) for x in e2["arms"]["ds001408/active_nf"]["target_nodes"]]] = +1.0
        return coh, [Path(r["adapter_path"]) for r in recs], b_stim, 0.40

    if cohort_key == "ds004021_visuomotor_adapt":
        coh, recs = build_v8_ds004021_cohort()
        return coh, [Path(r["adapter_path"]) for r in recs], None, 0.0

    raise ValueError(cohort_key)


def _rollout_subject_worker(task: tuple[int, str, list[V8SegmentSpec], list[np.ndarray] | None, float, list[int], list[int], dict[str, float], np.ndarray | None, float]) -> tuple[int, np.ndarray]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    idx, ad_path, segs_tmpl, obs_u, tr_sec, ev, pre, p_dict, b_stim, kappa = task
    base = load_frozen_mou_baseline(ad_path)
    op = V8TwoStageSTCOperator(PREREG_V8_OP_CFG, max_doubling_iters=24, tol=1.0e-10)
    if b_stim is not None:
        u_sub, _ = compute_linear_response_u_ext(base, b_stim, kappa_stim=kappa)
        segs = [
            V8SegmentSpec(
                duration_days=s.duration_days,
                u_ext_active=u_sub if not np.allclose(s.u_ext_active, 1.0) else s.u_ext_active,
                mode=s.mode, pulse_days=s.pulse_days, cycle_days=s.cycle_days,
            )
            for s in segs_tmpl
        ]
    else:
        segs = segs_tmpl
    c_len = max(max(ev), max(pre)) + 1
    tr = op.rollout(
        base, segs[: c_len - 1], V8Parameters(**p_dict),
        obs_u_ext=None if obs_u is None else obs_u[:c_len],
        sample_tr_sec=tr_sec, compute_lag_readouts=False,
    )
    triu = np.triu_indices(200, k=1)
    pred_dfc = (tr.FC0[ev].mean(axis=0) - tr.FC0[pre].mean(axis=0))[triu]
    return idx, pred_dfc


def _paired_stats(own: np.ndarray, ref: np.ndarray, lower_is_better: bool) -> dict[str, Any]:
    diff = own - ref
    mean_d = float(np.mean(diff))
    t_stat, p_t = ttest_rel(own, ref)
    try:
        _, p_w = wilcoxon(diff)
    except Exception:
        p_w = 1.0
    better_frac = float(np.mean(diff < 0.0) if lower_is_better else np.mean(diff > 0.0))
    return {
        "mean_own": round(float(np.mean(own)), 6),
        "mean_ref": round(float(np.mean(ref)), 6),
        "mean_diff_own_minus_ref": round(mean_d, 7),
        "own_better_frac": round(better_frac, 4),
        "paired_t_p": round(float(p_t), 4) if np.isfinite(p_t) else 1.0,
        "wilcoxon_p": round(float(p_w), 4) if np.isfinite(p_w) else 1.0,
    }


def _swap_perm_p(metric_mat: np.ndarray, lower_is_better: bool, n_perm: int = 10000, seed: int = 202605) -> float:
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
    return round(float((hits + 1) / (n_perm + 1)), 4)


def main() -> None:
    t0 = time.perf_counter()
    atlas = VolumetricSchaefer200Atlas()
    e3 = json.loads(Path("results/v8/e3/v8_e3_joint_inversion_report.json").read_text(encoding="utf-8"))
    p_dict = e3["joint11_nested_inversion"]["models"]["M3_STC_Core"]["params"]
    op = V8TwoStageSTCOperator(PREREG_V8_OP_CFG, max_doubling_iters=24, tol=1.0e-10)
    triu = np.triu_indices(200, k=1)

    arms = [
        "ds005598_reward_motor",
        "ds005598_visuomotor_rot",
        "ds006693_aOFC_cTBS",
        "ds006693_pOFC_cTBS",
        "ds008064_trd_rtms",
        "ds003037_active_rtms",
        "ds001408_active_nf",
        "ds004021_visuomotor_adapt",
    ]
    n_workers = min(12, os.cpu_count() or 4)
    per_arm_out: dict[str, Any] = {}
    pool_own_wb, pool_swp_wb, pool_grp_wb = [], [], []
    pool_own_tg, pool_swp_tg, pool_grp_tg = [], [], []
    pool_own_cs, pool_swp_cs, pool_grp_cs = [], [], []

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for arm_key in arms:
            coh, ad_paths, b_stim, kappa = _subject_adapter_paths(arm_key, atlas)
            n_s = int(coh.subject_fc0_obs.shape[0])
            assert len(ad_paths) == n_s, f"{arm_key}: {len(ad_paths)} != {n_s}"
            ev, pre = list(coh.eval_indices), list(coh.pre_indices)
            intra_m, cross_m = _circuit_edge_masks(200, triu, coh.get_active_nodes())
            tgt_m = intra_m | cross_m

            obs_mat = (coh.subject_fc0_obs[:, ev].mean(axis=1) - coh.subject_fc0_obs[:, pre].mean(axis=1))[:, triu[0], triu[1]]

            c_len = max(max(ev), max(pre)) + 1
            tr_g = op.rollout(
                coh.baseline, coh.segments[: c_len - 1], V8Parameters(**p_dict),
                obs_u_ext=None if coh.obs_u_ext is None else coh.obs_u_ext[:c_len],
                sample_tr_sec=coh.tr_sec, compute_lag_readouts=False,
            )
            pred_grp = (tr_g.FC0[ev].mean(axis=0) - tr_g.FC0[pre].mean(axis=0))[triu]

            tasks = [
                (s, str(ad_paths[s]), coh.segments, coh.obs_u_ext, float(coh.tr_sec), ev, pre, p_dict, b_stim, kappa)
                for s in range(n_s)
            ]
            pred_mat = np.empty_like(obs_mat)
            for fut in as_completed([ex.submit(_rollout_subject_worker, tk) for tk in tasks]):
                s_idx, pv = fut.result()
                pred_mat[s_idx] = pv

            wb_mat = np.empty((n_s, n_s), dtype=np.float64)
            tg_mat = np.empty((n_s, n_s), dtype=np.float64)
            cs_mat = np.empty((n_s, n_s), dtype=np.float64)
            for s in range(n_s):
                diff = obs_mat[s][None, :] - pred_mat
                wb_mat[s] = np.mean(diff**2, axis=1)
                tg_mat[s] = np.mean(diff[:, tgt_m] ** 2, axis=1)
                o_n = np.linalg.norm(obs_mat[s])
                p_n = np.linalg.norm(pred_mat, axis=1)
                cs_mat[s] = (pred_mat @ obs_mat[s]) / np.maximum(o_n * p_n, 1e-12)

            off_mask = ~np.eye(n_s, dtype=bool)
            own_wb = np.diag(wb_mat)
            swp_wb = np.array([wb_mat[s, off_mask[s]].mean() for s in range(n_s)])
            grp_wb = np.mean((obs_mat - pred_grp[None, :]) ** 2, axis=1)
            frz_wb = np.mean(obs_mat**2, axis=1)

            own_tg = np.diag(tg_mat)
            swp_tg = np.array([tg_mat[s, off_mask[s]].mean() for s in range(n_s)])
            grp_tg = np.mean((obs_mat[:, tgt_m] - pred_grp[None, tgt_m]) ** 2, axis=1)
            frz_tg = np.mean(obs_mat[:, tgt_m] ** 2, axis=1)

            own_cs = np.diag(cs_mat)
            swp_cs = np.array([cs_mat[s, off_mask[s]].mean() for s in range(n_s)])
            grp_cs = (obs_mat @ pred_grp) / np.maximum(np.linalg.norm(obs_mat, axis=1) * np.linalg.norm(pred_grp), 1e-12)

            per_arm_out[arm_key] = {
                "n_subjects": n_s,
                "mean_frozen_wb_mse": round(float(np.mean(frz_wb)), 6),
                "mean_frozen_tgt_mse": round(float(np.mean(frz_tg)), 6),
                "wb_mse_own_vs_swapped": {**_paired_stats(own_wb, swp_wb, True), "perm_p_10k": _swap_perm_p(wb_mat, True)},
                "wb_mse_own_vs_group": _paired_stats(own_wb, grp_wb, True),
                "tgt_mse_own_vs_swapped": {**_paired_stats(own_tg, swp_tg, True), "perm_p_10k": _swap_perm_p(tg_mat, True)},
                "tgt_mse_own_vs_group": _paired_stats(own_tg, grp_tg, True),
                "cos_wb_own_vs_swapped": {**_paired_stats(own_cs, swp_cs, False), "perm_p_10k": _swap_perm_p(cs_mat, False)},
                "cos_wb_own_vs_group": _paired_stats(own_cs, grp_cs, False),
            }
            pool_own_wb.append(own_wb); pool_swp_wb.append(swp_wb); pool_grp_wb.append(grp_wb)
            pool_own_tg.append(own_tg); pool_swp_tg.append(swp_tg); pool_grp_tg.append(grp_tg)
            pool_own_cs.append(own_cs); pool_swp_cs.append(swp_cs); pool_grp_cs.append(grp_cs)

    pooled = {
        "n_subject_arm_observations": int(sum(len(x) for x in pool_own_wb)),
        "wb_mse_own_vs_swapped": _paired_stats(np.concatenate(pool_own_wb), np.concatenate(pool_swp_wb), True),
        "wb_mse_own_vs_group": _paired_stats(np.concatenate(pool_own_wb), np.concatenate(pool_grp_wb), True),
        "tgt_mse_own_vs_swapped": _paired_stats(np.concatenate(pool_own_tg), np.concatenate(pool_swp_tg), True),
        "tgt_mse_own_vs_group": _paired_stats(np.concatenate(pool_own_tg), np.concatenate(pool_grp_tg), True),
        "cos_wb_own_vs_swapped": _paired_stats(np.concatenate(pool_own_cs), np.concatenate(pool_swp_cs), False),
        "cos_wb_own_vs_group": _paired_stats(np.concatenate(pool_own_cs), np.concatenate(pool_grp_cs), False),
    }

    report = {
        "audit": "Audit 5: Participant Baseline-Swap Personalization Test (Frozen J11 M3_STC_Core)",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "pooled_across_8_active_arms": pooled,
        "per_arm": per_arm_out,
    }
    out = Path("results/v8_audit/baseline_swap_personalization.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Audit 5] Done in {report['elapsed_sec']}s -> {out}", flush=True)
    print("  POOLED (n=%d):" % pooled["n_subject_arm_observations"], flush=True)
    print("    WB MSE  Own vs Swapped:", pooled["wb_mse_own_vs_swapped"], flush=True)
    print("    Tgt MSE Own vs Swapped:", pooled["tgt_mse_own_vs_swapped"], flush=True)
    print("    Cos WB  Own vs Swapped:", pooled["cos_wb_own_vs_swapped"], flush=True)
    for k, v in per_arm_out.items():
        w = v["wb_mse_own_vs_swapped"]
        t = v["tgt_mse_own_vs_swapped"]
        c = v["cos_wb_own_vs_swapped"]
        print(
            f"    {k:26s} (n={v['n_subjects']:2d}) | WB diff={w['mean_diff_own_minus_ref']:+.2e} (p={w['perm_p_10k']:.3f}) "
            f"| Tgt diff={t['mean_diff_own_minus_ref']:+.2e} (p={t['perm_p_10k']:.3f}) "
            f"| Cos diff={c['mean_diff_own_minus_ref']:+.4f} (p={c['perm_p_10k']:.3f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
