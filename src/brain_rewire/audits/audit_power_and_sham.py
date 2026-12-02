from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from brain_rewire.data.atlas import VolumetricSchaefer200Atlas
from brain_rewire.experiments.cohorts import (
    build_v8_ds001408_cohorts,
    build_v8_ds003037_cohorts,
    build_v8_ds006693_cohort,
    build_v8_joint11_cohorts,
)
from brain_rewire.experiments.gate_b import PREREG_V8_INV_CFG, PREREG_V8_OP_CFG, serialize_v8_inv
from brain_rewire.stc.inversion import V8CohortObservation, V8InversionConfig, V8NestedInverter, _circuit_edge_masks
from brain_rewire.stc.operator import V8_NESTED_MODELS, V8Parameters, V8TwoStageSTCOperator


def _chen_chen_ebic(chi2_m: float, k: int, bic_pen: float, gamma: float = 0.5, p_total: int = 5) -> float:
    return float(chi2_m + k * bic_pen + 2.0 * gamma * math.log(math.comb(p_total, k)))


def _single_arm_worker(coh: V8CohortObservation, n_workers: int = 1) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    cache_path = Path("results/v8_audit/_arm_cache") / f"{coh.cohort_id}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    cfg = V8InversionConfig(**{**PREREG_V8_INV_CFG.__dict__, "n_workers": int(n_workers), "n_bootstrap": 0})
    inv = V8NestedInverter(PREREG_V8_OP_CFG, cfg, tol=1.0e-10)
    res = inv.invert([coh], run_bootstrap=False)
    ser = serialize_v8_inv(res)
    cc_ebic = {
        nm: _chen_chen_ebic(m.chi2, m.k, res.bic_penalty_per_param, cfg.ebic_gamma, 5)
        for nm, m in res.models.items()
    }
    win_cc = min(V8_NESTED_MODELS, key=lambda m: cc_ebic[m])
    chi2_0 = res.models["M0_Null"].chi2
    syn = ("M2_Fast_Tag", "M3_STC_Core", "M4_Unified_Sym_STC", "M5_Unified_Directed_STC")
    out = {
        "cohort_id": coh.cohort_id,
        "n_subjects": int(coh.subject_fc0_obs.shape[0]) if coh.subject_fc0_obs is not None else 1,
        "n_effective_scans": res.n_effective_scans,
        "projected_noise_var": res.projected_noise_var,
        "winner_bic": res.winner_bic,
        "winner_ebic_coded": res.winner_ebic,
        "winner_ebic_chen_chen": win_cc,
        "clears_ebic_coded_any": bool(res.winner_ebic != "M0_Null"),
        "clears_ebic_coded_synaptic": bool(res.winner_ebic in syn),
        "clears_ebic_cc_synaptic": bool(win_cc in syn),
        "M1_delta_chi2": round(res.models["M1_Gain_Only"].delta_chi2_vs_null, 4),
        "M2_delta_chi2": round(res.models["M2_Fast_Tag"].delta_chi2_vs_null, 4),
        "M3_delta_chi2": round(res.models["M3_STC_Core"].delta_chi2_vs_null, 4),
        "M5_delta_chi2": round(res.models["M5_Unified_Directed_STC"].delta_chi2_vs_null, 4),
        "M3_delta_bic": round(res.models["M3_STC_Core"].delta_bic_vs_null, 4),
        "M3_delta_ebic_coded": round(res.models["M3_STC_Core"].delta_ebic_vs_null, 4),
        "M3_delta_ebic_chen_chen": round(chi2_0 - cc_ebic["M3_STC_Core"], 4),
        "best_model_delta_ebic_coded": round(res.models[res.winner_ebic].delta_ebic_vs_null, 4),
        "best_model_delta_ebic_cc": round(chi2_0 - cc_ebic[win_cc], 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "full_inversion": ser,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"  [Arm Done] {coh.cohort_id:26s} ({out['elapsed_sec']:6.1f}s, nw={n_workers}) | "
        f"M3 dChi2={out['M3_delta_chi2']:6.2f} | win(cod/CC)={out['winner_ebic_coded']}/{out['winner_ebic_chen_chen']}",
        flush=True,
    )
    return out


def _mse_gain_decomp(obs: np.ndarray, pred: np.ndarray, pre_fc: np.ndarray) -> dict[str, Any]:
    mse_frz = float(np.mean(obs**2))
    mse_pred = float(np.mean((obs - pred) ** 2))
    gain_pct = 100.0 * (mse_frz - mse_pred) / max(mse_frz, 1e-12)
    cos = float(np.dot(obs, pred) / (np.linalg.norm(obs) * np.linalg.norm(pred) + 1e-12))

    X_rtm = np.column_stack([np.ones_like(pre_fc), pre_fc])
    coef_obs, _, _, _ = np.linalg.lstsq(X_rtm, obs, rcond=None)
    coef_pred, _, _, _ = np.linalg.lstsq(X_rtm, pred, rcond=None)
    obs_rtm, pred_rtm = X_rtm @ coef_obs, X_rtm @ coef_pred
    obs_res, pred_res = obs - obs_rtm, pred - pred_rtm

    dot_tot = float(np.mean(obs * pred))
    dot_rtm = float(np.mean(obs_rtm * pred_rtm))
    dot_res = float(np.mean(obs_res * pred_res))
    r_obs_pre = float(np.corrcoef(obs, pre_fc)[0, 1])
    r_pred_pre = float(np.corrcoef(pred, pre_fc)[0, 1])
    cos_res = float(np.dot(obs_res, pred_res) / (np.linalg.norm(obs_res) * np.linalg.norm(pred_res) + 1e-12))

    return {
        "mse_frozen": round(mse_frz, 6),
        "mse_pred": round(mse_pred, 6),
        "mse_pct_gain": round(gain_pct, 3),
        "cos_sim": round(cos, 4),
        "obs_rms": round(float(np.sqrt(mse_frz)), 5),
        "pred_rms": round(float(np.sqrt(np.mean(pred**2))), 5),
        "obs_mean": round(float(np.mean(obs)), 5),
        "pred_mean": round(float(np.mean(pred)), 5),
        "corr_obs_with_pre_fc0_rtm": round(r_obs_pre, 4),
        "corr_pred_with_pre_fc0": round(r_pred_pre, 4),
        "obs_rtm_slope_on_pre_fc0": round(float(coef_obs[1]), 4),
        "pred_slope_on_pre_fc0": round(float(coef_pred[1]), 4),
        "inner_prod_total": round(dot_tot, 7),
        "inner_prod_rtm_component": round(dot_rtm, 7),
        "inner_prod_residual_specific": round(dot_res, 7),
        "rtm_share_of_alignment_pct": round(100.0 * dot_rtm / dot_tot, 1) if abs(dot_tot) > 1e-12 else 0.0,
        "residual_specific_cos": round(cos_res, 4),
    }


def run_active_minus_sham_did(atlas: VolumetricSchaefer200Atlas) -> dict[str, Any]:
    e3 = json.loads(Path("results/v8/e3/v8_e3_joint_inversion_report.json").read_text(encoding="utf-8"))
    p_j11 = V8Parameters(**e3["joint11_nested_inversion"]["models"]["M3_STC_Core"]["params"])
    op = V8TwoStageSTCOperator(PREREG_V8_OP_CFG, max_doubling_iters=24, tol=1.0e-10)
    triu = np.triu_indices(200, k=1)

    pairs: list[tuple[str, V8CohortObservation, V8CohortObservation]] = [
        (
            "ds006693_aOFC_vs_arm_sham",
            build_v8_ds006693_cohort(arm="aOFC", condition="active_ctbs", stim_mode="linresp", atlas=atlas),
            build_v8_ds006693_cohort(arm="aOFC", condition="sham_ss", stim_mode="linresp", atlas=atlas),
        ),
        (
            "ds006693_pOFC_vs_arm_sham",
            build_v8_ds006693_cohort(arm="pOFC", condition="active_ctbs", stim_mode="linresp", atlas=atlas),
            build_v8_ds006693_cohort(arm="pOFC", condition="sham_ss", stim_mode="linresp", atlas=atlas),
        ),
        (
            "ds003037_active_vs_sham_rtms",
            build_v8_ds003037_cohorts("linresp")["active_rtms"][0],
            build_v8_ds003037_cohorts("linresp")["sham_rtms"][0],
        ),
        (
            "ds001408_active_vs_sham_nf",
            build_v8_ds001408_cohorts("linresp")["active_nf"][0],
            build_v8_ds001408_cohorts("linresp")["sham_nf"][0],
        ),
    ]

    did_out: dict[str, Any] = {}
    for label, c_act, c_shm in pairs:
        intra_m, cross_m = _circuit_edge_masks(200, triu, c_act.get_active_nodes())
        tgt_m = intra_m | cross_m

        def _obs_delta(c: V8CohortObservation) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            ev, pre = c.eval_indices, c.pre_indices
            pre_fc = c.fc0_obs[pre].mean(axis=0)[triu]
            dfc = (c.fc0_obs[ev].mean(axis=0) - c.fc0_obs[pre].mean(axis=0))[triu]
            dalff = np.log(np.maximum(c.alff_obs[ev].mean(axis=0), 1e-12)) - np.log(np.maximum(c.alff_obs[pre].mean(axis=0), 1e-12))
            return dfc, dalff, pre_fc

        obs_act, alff_act, pre_act = _obs_delta(c_act)
        obs_shm, alff_shm, pre_shm = _obs_delta(c_shm)
        obs_did = obs_act - obs_shm
        alff_did = alff_act - alff_shm

        tr_act = op.rollout(c_act.baseline, c_act.segments, p_j11, obs_u_ext=c_act.obs_u_ext, sample_tr_sec=c_act.tr_sec, compute_lag_readouts=False)
        pred_act = (tr_act.FC0[c_act.eval_indices].mean(axis=0) - tr_act.FC0[c_act.pre_indices].mean(axis=0))[triu]
        pred_alff = np.log(np.maximum(tr_act.ALFF[c_act.eval_indices].mean(axis=0), 1e-12)) - np.log(np.maximum(tr_act.ALFF[c_act.pre_indices].mean(axis=0), 1e-12))

        tr_shm = op.rollout(c_shm.baseline, c_shm.segments, p_j11, obs_u_ext=c_shm.obs_u_ext, sample_tr_sec=c_shm.tr_sec, compute_lag_readouts=False)
        pred_on_shm_base = (tr_shm.FC0[c_shm.eval_indices].mean(axis=0) - tr_shm.FC0[c_shm.pre_indices].mean(axis=0))[triu]

        def _did_metrics(obs_v: np.ndarray, pred_v: np.ndarray) -> dict[str, Any]:
            wb_frz, wb_pr = float(np.mean(obs_v**2)), float(np.mean((obs_v - pred_v) ** 2))
            tg_frz, tg_pr = float(np.mean(obs_v[tgt_m] ** 2)), float(np.mean((obs_v[tgt_m] - pred_v[tgt_m]) ** 2))
            cw = float(np.dot(obs_v, pred_v) / (np.linalg.norm(obs_v) * np.linalg.norm(pred_v) + 1e-12))
            ct = float(np.dot(obs_v[tgt_m], pred_v[tgt_m]) / (np.linalg.norm(obs_v[tgt_m]) * np.linalg.norm(pred_v[tgt_m]) + 1e-12))
            return {
                "wb_mse_pct_gain": round(100.0 * (wb_frz - wb_pr) / max(wb_frz, 1e-12), 3),
                "wb_beats_null": bool(wb_pr < wb_frz - 1e-12),
                "tgt_mse_pct_gain": round(100.0 * (tg_frz - tg_pr) / max(tg_frz, 1e-12), 3),
                "tgt_beats_null": bool(tg_pr < tg_frz - 1e-12),
                "cos_wb": round(cw, 4),
                "cos_tgt": round(ct, 4),
                "obs_tgt_mean": round(float(obs_v[tgt_m].mean()), 5),
                "pred_tgt_mean": round(float(pred_v[tgt_m].mean()), 5),
                "tgt_sign_match": bool(np.sign(obs_v[tgt_m].mean()) == np.sign(pred_v[tgt_m].mean())),
            }

        alff_frz_d = float(np.mean(alff_did**2))
        alff_pr_d = float(np.mean((alff_did - pred_alff) ** 2))
        did_out[label] = {
            "n_active": int(c_act.subject_fc0_obs.shape[0]),
            "n_sham": int(c_shm.subject_fc0_obs.shape[0]),
            "did_active_minus_sham": {
                **_did_metrics(obs_did, pred_act),
                "alff_did_mse_pct_gain": round(100.0 * (alff_frz_d - alff_pr_d) / max(alff_frz_d, 1e-12), 3),
            },
            "active_alone_wb_decomp": _mse_gain_decomp(obs_act, pred_act, pre_act),
            "sham_alone_wb_decomp": _mse_gain_decomp(obs_shm, pred_on_shm_base, pre_shm),
            "did_wb_decomp": _mse_gain_decomp(obs_did, pred_act, 0.5 * (pre_act + pre_shm)),
            "corr_obs_active_vs_obs_sham_wb": round(float(np.corrcoef(obs_act, obs_shm)[0, 1]), 4),
        }
    return did_out


def main() -> None:
    t0 = time.perf_counter()
    atlas = VolumetricSchaefer200Atlas()
    cohs_11 = build_v8_joint11_cohorts(stim_mode="linresp", atlas=atlas)

    did_res = run_active_minus_sham_did(atlas)
    Path("results/v8_audit/_arm_cache").mkdir(parents=True, exist_ok=True)
    Path("results/v8_audit/_arm_cache/_did.json").write_text(json.dumps(did_res, indent=2), encoding="utf-8")
    print(f"[Audit 3] Active-minus-Sham DiD done ({time.perf_counter() - t0:.1f}s)", flush=True)

    slow_ids = {"ds007022_training", "ds008064_trd_rtms", "ds002766_cast", "scidata2025_rtms"}
    fast_cohs = [c for c in cohs_11 if c.cohort_id not in slow_ids]
    slow_cohs = [c for c in cohs_11 if c.cohort_id in slow_ids]

    single_arm_out: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=len(fast_cohs)) as ex:
        for fut in as_completed([ex.submit(_single_arm_worker, c, 1) for c in fast_cohs]):
            r = fut.result()
            single_arm_out[r["cohort_id"]] = r

    with ThreadPoolExecutor(max_workers=len(slow_cohs)) as tex:
        for fut in as_completed([tex.submit(_single_arm_worker, c, 6) for c in slow_cohs]):
            r = fut.result()
            single_arm_out[r["cohort_id"]] = r

    ordered_single = {c.cohort_id: single_arm_out[c.cohort_id] for c in cohs_11}

    n_clear_any = sum(1 for v in ordered_single.values() if v["clears_ebic_coded_any"])
    n_clear_syn_coded = sum(1 for v in ordered_single.values() if v["clears_ebic_coded_synaptic"])
    n_clear_syn_cc = sum(1 for v in ordered_single.values() if v["clears_ebic_cc_synaptic"])

    report = {
        "audit": "Audit 3: Single-Arm Power Check (11 Active Arms) & Active-Minus-Sham DiD Specificity",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "single_arm_power_summary": {
            "n_active_arms": len(ordered_single),
            "clears_ebic_coded_any": f"{n_clear_any}/{len(ordered_single)}",
            "clears_ebic_coded_synaptic": f"{n_clear_syn_coded}/{len(ordered_single)}",
            "clears_ebic_chen_chen_synaptic": f"{n_clear_syn_cc}/{len(ordered_single)}",
        },
        "single_arm_power_11_active": ordered_single,
        "active_minus_sham_did": did_res,
    }
    out = Path("results/v8_audit/power_and_sham_did.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Audit 3] Done in {report['elapsed_sec']}s -> {out}", flush=True)
    print("  Single-arm power:", report["single_arm_power_summary"], flush=True)
    for cid, v in ordered_single.items():
        print(
            f"    {cid:26s} | n={v['n_subjects']:2d} | M3 dChi2={v['M3_delta_chi2']:6.2f} "
            f"| dBIC={v['M3_delta_bic']:+6.2f} | dEBIC(cod/CC)={v['M3_delta_ebic_coded']:+6.2f}/{v['M3_delta_ebic_chen_chen']:+6.2f} "
            f"| win(cod/CC)={v['winner_ebic_coded']}/{v['winner_ebic_chen_chen']}",
            flush=True,
        )
    print("  Active-minus-Sham DiD:", flush=True)
    for lbl, v in did_res.items():
        d = v["did_active_minus_sham"]
        a_rtm = v["active_alone_wb_decomp"]
        s_rtm = v["sham_alone_wb_decomp"]
        print(
            f"    {lbl:28s} | DiD WB={d['wb_mse_pct_gain']:+.2f}%, Tgt={d['tgt_mse_pct_gain']:+.2f}%, cos={d['cos_wb']:+.4f} "
            f"| RTM share act/shm={a_rtm['rtm_share_of_alignment_pct']}%/{s_rtm['rtm_share_of_alignment_pct']}% "
            f"| corr(obs,pre) act/shm={a_rtm['corr_obs_with_pre_fc0_rtm']:+.3f}/{s_rtm['corr_obs_with_pre_fc0_rtm']:+.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
