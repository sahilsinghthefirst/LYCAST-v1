from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from brain_rewire_v9.eeg_adapter import generate_synthetic_eeg_baseline
from brain_rewire_v9.inversion import V9CohortObservation, V9InversionConfig, V9NestedInverter
from brain_rewire_v9.lyapunov import solve_continuous_lyapunov_cayley_smith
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


def _make_synthetic_fmri_baseline(n_rois: int = 16, tr_sec: float = 2.0, seed: int = 20261) -> V9Baseline:
    rng = np.random.default_rng(seed)
    d0 = rng.uniform(0.55, 1.15, size=n_rois)
    W0 = rng.normal(0.0, 0.11, size=(n_rois, n_rois))
    np.fill_diagonal(W0, 0.0)
    J0 = -np.diag(d0) + W0
    F = rng.normal(0.0, 0.35, size=(n_rois, n_rois))
    Q0 = F @ F.T + 0.6 * np.eye(n_rois)
    C0 = np.abs(rng.normal(0.5, 0.4, size=(n_rois, n_rois)))
    C0 = 0.5 * (C0 + C0.T)
    np.fill_diagonal(C0, 0.0)
    Ct = build_structural_gate_matrix(C0, n_rois, floor_eps=0.05)
    return V9Baseline.from_generator(J0, Q0, tr_sec=tr_sec, C_tilde=Ct, hurwitz_margin=0.08)


def _make_multi_horizon_synth_cohorts(
    base_fmri: V9Baseline, base_eeg: V9Baseline | None = None
) -> list[tuple[V9Baseline, list[V9SegmentSpec], list[int], list[int], list[np.ndarray], list[int], bool, str]]:
    n = base_fmri.n_rois
    ones = np.ones(n, dtype=np.float64)
    tgt1 = list(range(0, max(3, n // 5)))
    tgt2 = list(range(n // 3, n // 3 + max(3, n // 5)))

    b1 = np.zeros(n); b1[tgt1] = -1.0
    u1 = drive_to_u_ext(b1 * 0.50)
    b2 = np.zeros(n); b2[tgt2] = +1.0
    u2, _ = compute_linear_response_u_ext(base_fmri, b2, kappa_stim=0.50)

    specs = [
        (
            base_fmri,
            [V9SegmentSpec(1.0, ones, "continuous"), V9SegmentSpec(14.0, u1, "continuous")],
            [2], [0], [ones, ones, u1], tgt1, True, "synth_fmri_14d_cast",
        ),
        (
            base_fmri,
            [V9SegmentSpec(0.5 / 24.0, u2, "continuous"), V9SegmentSpec(10.0 / (24.0 * 60.0), ones, "continuous")],
            [2], [0], [ones, ones, ones], tgt2, False, "synth_fmri_30m_rtms",
        ),
        (
            base_fmri,
            [V9SegmentSpec(28.0, u2, "pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0)],
            [1], [0], [ones, ones], tgt2, False, "synth_fmri_28d_pulsed",
        ),
    ]
    if base_eeg is not None:
        ne = base_eeg.n_rois
        oe = np.ones(ne, dtype=np.float64)
        te = list(range(0, max(3, ne // 5)))
        be = np.zeros(ne); be[te] = +1.0
        ue, _ = compute_linear_response_u_ext(base_eeg, be, kappa_stim=0.50)
        specs.append(
            (
                base_eeg,
                [V9SegmentSpec(0.5 / 24.0, ue, "continuous"), V9SegmentSpec(10.0 / (24.0 * 60.0), oe, "continuous")],
                [2], [0], [oe, oe, oe], te, False, "synth_eeg_10ms_acute",
            )
        )
    return specs


def _simulate_cohort_obs(
    op: V9TwoStageSTCOperator,
    spec: tuple[V9Baseline, list[V9SegmentSpec], list[int], list[int], list[np.ndarray], list[int], bool, str],
    true_params: V9Parameters,
    is_lin2r: bool,
    noise_std: float,
    n_subjects: int,
    seed: int,
) -> V9CohortObservation:
    base, segs, ev, pre, obs_u, tgt, has_act, cid = spec
    traj = (
        op.rollout_linear_two_rate(base, segs, true_params, obs_u_ext=obs_u, sample_tr_sec=base.tr_sec)
        if is_lin2r
        else op.rollout(base, segs, true_params, obs_u_ext=obs_u, sample_tr_sec=base.tr_sec)
    )
    rng = np.random.default_rng(seed)
    n_t, n = traj.FC0.shape[0], base.n_rois
    sfc = np.broadcast_to(traj.FC0[None, :, :, :], (n_subjects, n_t, n, n)).copy()
    sal = np.broadcast_to(traj.ALFF[None, :, :], (n_subjects, n_t, n)).copy()
    sas = np.broadcast_to(traj.FC_lag_asym[None, :, :, :], (n_subjects, n_t, n, n)).copy()

    if noise_std > 0.0:
        for s in range(n_subjects):
            for t in range(n_t):
                e_f = rng.normal(0.0, noise_std, size=(n, n))
                e_f = 0.5 * (e_f + e_f.T)
                np.fill_diagonal(e_f, 0.0)
                sfc[s, t] = np.clip(sfc[s, t] + e_f, -0.99, 0.99)
                sal[s, t] = sal[s, t] * np.exp(rng.normal(0.0, noise_std, size=n))
                e_a = rng.normal(0.0, 0.5 * noise_std, size=(n, n))
                e_a = 0.5 * (e_a - e_a.T)
                sas[s, t] = sas[s, t] + e_a

    return V9CohortObservation(
        cohort_id=cid,
        baseline=base,
        segments=segs,
        eval_indices=ev,
        pre_indices=pre,
        fc0_obs=sfc.mean(axis=0),
        alff_obs=sal.mean(axis=0),
        fc_lag_asym_obs=sas.mean(axis=0),
        obs_u_ext=obs_u,
        has_active_obs_drive=has_act,
        subject_fc0_obs=sfc,
        subject_alff_obs=sal,
        subject_fc_lag_asym_obs=sas,
        target_nodes=tgt,
        tr_sec=base.tr_sec,
        n_effective_scans=n_subjects,
        baseline_difference=True,
    )


def _a3_scenario_worker(
    task: tuple[str, dict[str, Any], list[Any], dict[str, Any], bool, float, str, int, bool]
) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    sc_name, op_cfg_d, sc_specs, p_true_d, is_lin, n_std, exp_win, seed_base, fit_m45 = task
    cfg = V9OperatorConfig(**op_cfg_d)
    op = V9TwoStageSTCOperator(cfg, max_doubling_iters=24, tol=1.0e-10)
    inv = V9NestedInverter(cfg, V9InversionConfig(n_workers=1, max_nfev_per_start=16), max_doubling_iters=24, tol=1.0e-10)
    p_true = V9Parameters(**p_true_d)
    cohs_s = [_simulate_cohort_obs(op, sp, p_true, is_lin, n_std, 16, seed_base + j) for j, sp in enumerate(sc_specs)]
    r = inv.invert(cohs_s, fit_m4_m5=fit_m45, run_bootstrap=False)
    p_hat = r.models[exp_win].params
    free_p = r.models[exp_win].free_params
    mae = float(np.mean([abs(getattr(p_hat, k) - getattr(p_true, k)) for k in free_p])) if free_p else 0.0
    return {
        "scenario": sc_name,
        "expected": exp_win,
        "winner_ebic": r.winner_ebic,
        "correct": bool(r.winner_ebic == exp_win),
        "param_mae": round(mae, 5),
        "fitted_params": {k: round(float(getattr(p_hat, k)), 4) for k in ("eta", "alpha", "beta", "gamma", "rho")},
        "d_ebic_m3_vs_lin2r": round(r.models["M_Lin2R"].ebic - r.models["M3_STC_Core"].ebic, 3),
    }


def run_gate_a(
    op_cfg: V9OperatorConfig | None = None,
    save_path: Path | None = Path("results/v9_dev/gate_a_report.json"),
    verbose: bool = True,
    n_workers: int = 14,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = op_cfg or V9OperatorConfig()
    op = V9TwoStageSTCOperator(cfg, max_doubling_iters=26, tol=1.0e-12)
    base_fmri = _make_synthetic_fmri_baseline(n_rois=16, tr_sec=2.0, seed=20261)
    base_eeg, _, eeg_rep = generate_synthetic_eeg_baseline(n_channels=16, dt_sec=0.010, n_samples=4000, seed=202690)
    ones = np.ones(16, dtype=np.float64)

    a0, _ = op._active_activity(base_fmri, np.zeros((16, 16)), np.zeros((16, 16)), np.zeros(16), ones)
    fp_err = float(np.max(np.abs(a0 - 1.0)))

    b_drv = np.zeros(16); b_drv[:4] = -0.50
    u_drv = drive_to_u_ext(b_drv)
    tr_null = op.rollout(base_fmri, [V9SegmentSpec(14.0, u_drv, "continuous")], V9Parameters(eta=0, alpha=0, beta=0, gamma=0, rho=0.5))
    null_err = float(np.max(np.abs(tr_null.FC0[-1] - tr_null.FC0[0])))

    op_vjp = V9TwoStageSTCOperator(cfg, max_doubling_iters=28, tol=1.0e-14)
    rng = np.random.default_rng(77)
    W_l = rng.normal(0, 1, (16, 16)); W_l = 0.5 * (W_l + W_l.T)
    w_a = rng.normal(0, 1, 16)
    segs_vjp = [
        V9SegmentSpec(2.0, u_drv, "pulsed", pulse_days=0.1, cycle_days=1.0),
        V9SegmentSpec(0.05, u_drv, "continuous"),
    ]
    p_vjp = V9Parameters(eta=1.1, alpha=2.3, beta=0.7, gamma=0.8, rho=0.35)
    _, grads_adj = op_vjp.rollout_and_vjp_scalar_loss(base_fmri, segs_vjp, p_vjp, W_l, w_a)
    vjp_rel_errs: dict[str, float] = {}
    eps = 5.0e-5
    for k in ("eta", "alpha", "beta", "gamma", "rho"):
        val = getattr(p_vjp, k)
        lp, _ = op_vjp.rollout_and_vjp_scalar_loss(base_fmri, segs_vjp, p_vjp.model_copy(update={k: val + eps}), W_l, w_a)
        lm, _ = op_vjp.rollout_and_vjp_scalar_loss(base_fmri, segs_vjp, p_vjp.model_copy(update={k: val - eps}), W_l, w_a)
        fd = (lp - lm) / (2.0 * eps)
        vjp_rel_errs[k] = float(abs(grads_adj[k] - fd) / max(abs(fd), 1.0e-12))
    max_vjp_err = max(vjp_rel_errs.values())

    p_182 = V9Parameters(eta=1.5, alpha=3.5, beta=0.3, gamma=1.0, rho=0.5)
    b_p = np.zeros(16); b_p[:4] = +0.50
    u_p = drive_to_u_ext(b_p)
    seg_182 = [V9SegmentSpec(182.0, u_p, "pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0)]
    tr_exact = op.rollout(base_fmri, seg_182, p_182, compute_lag_readouts=False, use_macro_projection=False)
    tr_proj = op.rollout(base_fmri, seg_182, p_182, compute_lag_readouts=False, use_macro_projection=True)
    proj_182_err = float(np.max(np.abs(tr_proj.FC0[-1] - tr_exact.FC0[-1])))

    stress_results = []
    p_ext = V9Parameters(eta=4.0, alpha=12.0, beta=2.0, gamma=4.0, rho=0.5)
    for lbl, dt_s in [("EEG_5ms", 0.005), ("EEG_10ms", 0.010), ("fMRI_1.25s", 1.25), ("fMRI_3.0s", 3.0)]:
        b_t = base_eeg if "EEG" in lbl else _make_synthetic_fmri_baseline(16, tr_sec=dt_s, seed=20265)
        tr_s = op.rollout(b_t, [V9SegmentSpec(14.0, u_drv, "continuous")], p_ext, sample_tr_sec=dt_s)
        ok = (
            np.all(np.isfinite(tr_s.FC0))
            and tr_s.worst_max_real_eig < 0.0
            and tr_s.worst_min_sigma_eig > 0.0
            and tr_s.max_abs_c < cfg.capture_bound_cb
        )
        stress_results.append({
            "regime": lbl, "dt_sec": dt_s, "ok": bool(ok),
            "worst_max_real_eig": round(tr_s.worst_max_real_eig, 5),
            "worst_min_sigma_eig": round(tr_s.worst_min_sigma_eig, 6),
            "max_abs_c": round(tr_s.max_abs_c, 5),
        })

    gate_a1_pass = bool(
        fp_err <= 1.0e-14
        and null_err == 0.0
        and max_vjp_err <= 1.0e-7
        and proj_182_err <= 1.0e-3
        and all(s["ok"] for s in stress_results)
    )

    p_resp = V9Parameters(eta=1.5, alpha=3.0, beta=0.0, gamma=0.8, rho=0.5)
    b_lin = np.zeros(16); b_lin[:4] = +1.0
    u_lin, _ = compute_linear_response_u_ext(base_fmri, b_lin, kappa_stim=0.50)
    horizon_specs = [
        ("20min_acute", [V9SegmentSpec(20.0 / (24.0 * 60.0), u_drv, "continuous"), V9SegmentSpec(10.0 / (24.0 * 60.0), ones, "continuous")]),
        ("1h_learning", [V9SegmentSpec(1.0 / 24.0, u_p, "continuous"), V9SegmentSpec(10.0 / (24.0 * 60.0), ones, "continuous")]),
        ("7d_pulsed", [V9SegmentSpec(7.0, u_lin, "pulsed", pulse_days=0.75 / 24.0, cycle_days=1.0)]),
        ("14d_cast", [V9SegmentSpec(14.0, u_drv, "continuous")]),
        ("182d_pulsed", [V9SegmentSpec(182.0, u_p, "pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0)]),
    ]
    horizon_out = {}
    for h_name, h_segs in horizon_specs:
        tr_h = op.rollout(base_fmri, h_segs, p_resp, compute_lag_readouts=False)
        mx_dfc = float(np.max(np.abs(tr_h.FC0[-1] - tr_h.FC0[0])))
        horizon_out[h_name] = {
            "max_abs_dfc0": round(mx_dfc, 5),
            "max_abs_c": round(tr_h.max_abs_c, 5),
            "pass_ge_0p005": bool(mx_dfc >= 0.005),
        }

    p_365 = V9Parameters(eta=4.0, alpha=12.0, beta=0.0, gamma=0.0, rho=0.5)
    tr_365_cont = op.rollout(base_fmri, [V9SegmentSpec(365.0, u_p, "continuous")], p_365, compute_lag_readouts=False)
    tr_365_puls = op.rollout(base_fmri, [V9SegmentSpec(365.0, u_p, "pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0)], p_365, compute_lag_readouts=False)
    bound_365_ok = bool(tr_365_cont.max_abs_c < cfg.capture_bound_cb and tr_365_puls.max_abs_c < cfg.capture_bound_cb)

    cfg_clin = cfg.model_copy(update={"gate_bcm_by_drive": True})
    op_clin = V9TwoStageSTCOperator(cfg_clin, max_doubling_iters=24, tol=1.0e-11)
    base_clin = V9Baseline.from_generator(
        base_fmri.J0, base_fmri.Sigma_in0, tr_sec=2.0, C_tilde=base_fmri.C_tilde,
        theta_M_init=np.exp(0.25 * np.linspace(-2.0, 2.0, 16)),
    )
    tr_sham_clin = op_clin.rollout(base_clin, [V9SegmentSpec(14.0, ones, "continuous")], p_resp, compute_lag_readouts=False)
    clin_sham_drift = float(np.max(np.abs(tr_sham_clin.FC0[-1] - tr_sham_clin.FC0[0])))

    gate_a2_pass = bool(
        all(v["pass_ge_0p005"] for v in horizon_out.values())
        and bound_365_ok
        and clin_sham_drift <= 1.0e-14
    )

    base_fmri_a3 = _make_synthetic_fmri_baseline(n_rois=12, tr_sec=2.0, seed=20261)
    base_eeg_a3, _, _ = generate_synthetic_eeg_baseline(n_channels=12, dt_sec=0.010, n_samples=4000, seed=202690)
    specs_fmri = _make_multi_horizon_synth_cohorts(base_fmri_a3, base_eeg=None)
    specs_eeg_3h = _make_multi_horizon_synth_cohorts(base_eeg_a3, base_eeg=None)

    op_cfg_d = cfg.model_dump()
    p_zero_d = V9Parameters(eta=0, alpha=0, beta=0, gamma=0, rho=0.5).model_dump()
    null_tasks = [
        (f"Null_FA_{sd_i}", op_cfg_d, specs_fmri, p_zero_d, False, 0.04, "M0_RTM", 9000 + 31 * sd_i, False)
        for sd_i in range(6)
    ]
    rec_defs = [
        ("M0_RTM_clean", specs_fmri, V9Parameters(eta=0.0, alpha=0.0, beta=0.0, gamma=0.0, rho=0.5), False, 0.04, "M0_RTM", False),
        ("M1_Gain_Only", specs_fmri, V9Parameters(eta=0.0, alpha=0.0, beta=0.0, gamma=1.6, rho=0.5), False, 0.002, "M1_Gain_Only", False),
        ("M2_Fast_Tag", specs_fmri, V9Parameters(eta=1.8, alpha=0.0, beta=0.0, gamma=0.9, rho=0.5), False, 0.002, "M2_Fast_Tag", False),
        ("M3_STC_Core_fMRI", specs_fmri, V9Parameters(eta=1.4, alpha=3.2, beta=0.0, gamma=0.8, rho=0.5), False, 0.002, "M3_STC_Core", False),
        ("M3_STC_Core_EEG_10ms", specs_eeg_3h, V9Parameters(eta=1.4, alpha=3.2, beta=0.0, gamma=0.8, rho=0.5), False, 0.002, "M3_STC_Core", False),
        ("M4_Unified_Sym_STC", specs_fmri, V9Parameters(eta=1.4, alpha=3.0, beta=1.2, gamma=0.8, rho=0.5), False, 0.002, "M4_Unified_Sym_STC", True),
        ("M5_Unified_Directed_STC", specs_fmri, V9Parameters(eta=1.4, alpha=3.0, beta=1.1, gamma=0.8, rho=0.85), False, 0.001, "M5_Unified_Directed_STC", True),
        ("M_Lin2R_truth", specs_fmri, V9Parameters(eta=1.4, alpha=3.2, beta=0.0, gamma=0.8, rho=0.5), True, 0.002, "M_Lin2R", False),
    ]
    rec_tasks = [
        (nm, op_cfg_d, sp, pt.model_dump(), il, ns, ew, 7000 + idx * 17, fm)
        for idx, (nm, sp, pt, il, ns, ew, fm) in enumerate(rec_defs)
    ]

    all_tasks = null_tasks + rec_tasks
    results_by_name: dict[str, dict[str, Any]] = {}
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=min(n_workers, len(all_tasks))) as ex:
            for res_d in ex.map(_a3_scenario_worker, all_tasks):
                results_by_name[res_d["scenario"]] = res_d
    else:
        for tk in all_tasks:
            res_d = _a3_scenario_worker(tk)
            results_by_name[res_d["scenario"]] = res_d

    null_details = [
        {"seed_idx": i, "winner_ebic": results_by_name[f"Null_FA_{i}"]["winner_ebic"], "fa": not results_by_name[f"Null_FA_{i}"]["correct"]}
        for i in range(6)
    ]
    null_fas = sum(int(d["fa"]) for d in null_details)
    rec_rows = [results_by_name[nm] for nm, *_ in rec_defs]
    n_correct = sum(int(r["correct"]) for r in rec_rows)
    fmri_mae = float(results_by_name["M3_STC_Core_fMRI"]["param_mae"])
    eeg_mae = float(results_by_name["M3_STC_Core_EEG_10ms"]["param_mae"])
    scenarios = rec_defs

    gate_a3_pass = bool(
        null_fas == 0
        and n_correct == len(scenarios)
        and fmri_mae <= 0.05
        and eeg_mae <= 0.05
    )

    report = {
        "version": "LYCAST v9.0",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "op_config": cfg.model_dump(),
        "gate_a_all_pass": bool(gate_a1_pass and gate_a2_pass and gate_a3_pass),
        "gate_a1": {
            "pass": gate_a1_pass,
            "fixed_point_err": fp_err,
            "null_invariance_err": null_err,
            "vjp_rel_errs": {k: float(f"{v:.3e}") for k, v in vjp_rel_errs.items()},
            "max_vjp_rel_err": float(f"{max_vjp_err:.3e}"),
            "projective_182d_max_err": float(f"{proj_182_err:.3e}"),
            "stress_regimes": stress_results,
        },
        "gate_a2": {
            "pass": gate_a2_pass,
            "horizons": horizon_out,
            "stress_365d_continuous_max_abs_c": round(tr_365_cont.max_abs_c, 5),
            "stress_365d_pulsed_max_abs_c": round(tr_365_puls.max_abs_c, 5),
            "capture_bound_cb": cfg.capture_bound_cb,
            "clinical_sham_drift": clin_sham_drift,
        },
        "gate_a3": {
            "pass": gate_a3_pass,
            "null_false_alarms": f"{null_fas}/6",
            "null_details": null_details,
            "blind_recovery_score": f"{n_correct}/{len(scenarios)}",
            "fmri_m3_param_mae": round(fmri_mae, 5),
            "eeg_10ms_m3_param_mae": round(eeg_mae, 5),
            "eeg_baseline_fit": eeg_rep,
            "scenarios": rec_rows,
        },
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if verbose:
        print(
            f"[Gate A] ALL_PASS={report['gate_a_all_pass']} "
            f"(A1={gate_a1_pass}, A2={gate_a2_pass}, A3={gate_a3_pass}) in {report['elapsed_sec']}s",
            flush=True,
        )
        print(
            f"  A1: fp={fp_err:.2e}, null={null_err:.1e}, vjp_max={max_vjp_err:.2e}, proj182={proj_182_err:.2e}",
            flush=True,
        )
        print(
            f"  A2: 365d_cont_c={tr_365_cont.max_abs_c:.4f} < {cfg.capture_bound_cb}, "
            f"365d_puls_c={tr_365_puls.max_abs_c:.4f}, clin_sham={clin_sham_drift:.1e}",
            flush=True,
        )
        print(
            f"  A3: null_FA={null_fas}/6, blind={n_correct}/{len(scenarios)}, "
            f"fMRI_MAE={fmri_mae:.4f}, EEG_10ms_MAE={eeg_mae:.4f}",
            flush=True,
        )
    return report


if __name__ == "__main__":
    run_gate_a()
