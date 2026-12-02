from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import expm

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from brain_rewire.benchmarks.suite_a import (
    MINDY_ROLLOUT_SEED,
    ArmTaskSpec,
    FingerprintSubjectTask,
    _agg_stats,
    _compute_fingerprint_metrics,
    _cov_to_fc_and_lag,
    _fit_ridge_var1_matrix,
    build_25_arm_inventory,
    build_fingerprinting_tasks,
    fit_and_predict_mindy,
    fit_and_predict_mou_ec_diag_q,
    fit_and_predict_two_timescale_mou,
    fit_and_predict_var1_diag_q,
)
from brain_rewire.data.adapters import (
    _empirical_cov_and_fc,
    _empirical_lag_fc,
    _load_standardized_frames,
    fit_msc_group_mou_prior,
)
from brain_rewire.lyapunov.mou_cayley_smith import solve_lyapunov_smith_numpy, spectral_radius

ALL_7_MODELS: tuple[str, ...] = (
    "empirical_cov_carryforward",
    "ledoit_wolf_cov_carryforward",
    "var1_diag_q",
    "var1_full_noise_q",
    "mou_ec_diag_q",
    "mindy",
    "two_timescale_cayley_smith_mou",
)


def _ledoit_wolf_cov(Z: np.ndarray) -> tuple[np.ndarray, float]:
    X = Z - Z.mean(axis=0, keepdims=True)
    t, p = X.shape
    S = (X.T @ X) / float(max(t, 1))
    S = 0.5 * (S + S.T)
    mu = float(np.trace(S)) / float(p)
    delta2 = float(np.sum((S - mu * np.eye(p)) ** 2))
    X2 = X * X
    phi = float(np.sum((X2.T @ X2) / float(t) - S * S)) / float(max(t, 1))
    shrink = float(np.clip(phi / max(delta2, 1.0e-12), 0.0, 1.0))
    cov_lw = (1.0 - shrink) * S + shrink * mu * np.eye(p)
    return 0.5 * (cov_lw + cov_lw.T), shrink


def _cov_to_fc0(cov: np.ndarray) -> np.ndarray:
    std = np.sqrt(np.maximum(np.diag(cov), 1.0e-12))
    fc = np.clip(cov / np.outer(std, std), -1.0, 1.0)
    np.fill_diagonal(fc, 1.0)
    return 0.5 * (fc + fc.T)


def fit_and_predict_empirical_cov(Z_fit: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    cov, fc0 = _empirical_cov_and_fc(Z_fit)
    fit_sec = time.perf_counter() - t0
    return {
        "fc0": fc0, "fc_lag": None, "param_matrix": fc0, "param_name": "Emp_FC0",
        "psd_clip_energy_frac": 0.0, "fit_sec": fit_sec, "strict_stable": True,
    }


def fit_and_predict_ledoit_wolf(Z_fit: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    cov_lw, shrink = _ledoit_wolf_cov(Z_fit)
    fc0 = _cov_to_fc0(cov_lw)
    fit_sec = time.perf_counter() - t0
    return {
        "fc0": fc0, "fc_lag": None, "param_matrix": fc0, "param_name": "LW_FC0",
        "lw_shrinkage": shrink, "psd_clip_energy_frac": 0.0, "fit_sec": fit_sec, "strict_stable": True,
    }


def fit_and_predict_var1_full_q(
    Z_fit: np.ndarray, X_fit: np.ndarray, Y_fit: np.ndarray, tr_sec: float, C0: np.ndarray,
    M_prior: np.ndarray | None = None, Sigma0_prior: np.ndarray | None = None,
    ridge_alpha: float = 0.35, cov_shrink: float = 0.04, max_spectral_radius_M: float = 0.94,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    M = _fit_ridge_var1_matrix(X_fit, Y_fit, tr_sec, C0, M_prior, ridge_alpha, max_spectral_radius_M)
    Sigma0_emp, _ = _empirical_cov_and_fc(Z_fit)
    Sigma0_reg = (1.0 - cov_shrink) * Sigma0_emp + cov_shrink * (
        Sigma0_prior if Sigma0_prior is not None else np.diag(np.diag(Sigma0_emp))
    )
    Sigma0_reg = 0.5 * (Sigma0_reg + Sigma0_reg.T)
    Q_raw = Sigma0_reg - M @ Sigma0_reg @ M.T
    Q_raw = 0.5 * (Q_raw + Q_raw.T)
    ev, V = np.linalg.eigh(Q_raw)
    neg_e = float(np.sum(np.minimum(ev, 0.0) ** 2))
    tot_e = float(np.sum(ev**2)) + 1.0e-12
    psd_clip = float(np.sqrt(neg_e / tot_e))
    Q_psd = (V * np.maximum(ev, 1.0e-4)[None, :]) @ V.T
    Q_psd = 0.5 * (Q_psd + Q_psd.T)
    fit_sec = time.perf_counter() - t0
    Sigma0 = solve_lyapunov_smith_numpy(M, Q_psd, max_iters=24, tol=1.0e-12, check_stability=False)
    fc0, fc_lag = _cov_to_fc_and_lag(Sigma0, M @ Sigma0)
    L_q = (V * np.sqrt(np.maximum(ev, 1.0e-4))[None, :]) @ V.T
    L_q_off = L_q.copy()
    np.fill_diagonal(L_q_off, 0.0)
    return {
        "fc0": fc0, "fc_lag": fc_lag, "param_matrix": M, "param_name": "M",
        "subtr_L0_off": L_q_off, "psd_clip_energy_frac": psd_clip,
        "fit_sec": fit_sec, "strict_stable": bool(spectral_radius(M) < 1.0),
    }


def _eval_7_readouts(
    fc_mod: np.ndarray, fclag_mod: np.ndarray | None, fc_emp: np.ndarray, fclag_emp: np.ndarray
) -> dict[str, Any]:
    n = fc_emp.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    r_wb = float(np.corrcoef(fc_mod[iu, ju], fc_emp[iu, ju])[0, 1])
    h_diffs = np.array([fc_mod[i, i + 100] - fc_emp[i, i + 100] for i in range(100)], dtype=np.float64)
    h_mae = float(np.mean(np.abs(h_diffs)))
    out: dict[str, Any] = {
        "heldout_fc0_r": round(r_wb, 4),
        "homotopic_mae": round(h_mae, 4),
        "gate_pass_static": bool(r_wb >= 0.85 and h_mae <= 0.08),
    }
    if fclag_mod is None:
        out["heldout_fc_lag_r"] = None
        out["heldout_fc_lag_asym_r"] = None
    else:
        mask_off = ~np.eye(n, dtype=bool)
        r_lag = float(np.corrcoef(fclag_mod[mask_off], fclag_emp[mask_off])[0, 1])
        asym_mod = (fclag_mod - fclag_mod.T)[iu, ju]
        asym_emp = (fclag_emp - fclag_emp.T)[iu, ju]
        r_asym = float(np.corrcoef(asym_mod, asym_emp)[0, 1]) if np.std(asym_mod) > 1e-12 else 0.0
        out["heldout_fc_lag_r"] = round(r_lag, 4)
        out["heldout_fc_lag_asym_r"] = round(r_asym, 4)
    return out


_CTX: dict[str, Any] = {}


def _init_w(C0: np.ndarray, J_g: np.ndarray, S0_g: np.ndarray) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    _CTX.update({"C0": C0, "J_g": J_g, "S0_g": S0_g})


def _arm_worker(spec: ArmTaskSpec) -> tuple[str, dict[str, Any]]:
    C0, J_g, S0_g = _CTX["C0"], _CTX["J_g"], _CTX["S0_g"]
    zf_l, xf_l, yf_l, zt_l, xt_l, yt_l = [], [], [], [], [], []
    for _, fp, fs, tp, ts in spec.subject_splits:
        zf, xf, yf = _load_standardized_frames([Path(p) for p in fp], 200, 1, fs)
        zt, xt, yt = _load_standardized_frames([Path(p) for p in tp], 200, 1, ts)
        zf_l.append(zf); xf_l.append(xf); yf_l.append(yf)
        zt_l.append(zt); xt_l.append(xt); yt_l.append(yt)
    Z_fit, X_fit, Y_fit = np.vstack(zf_l), np.vstack(xf_l), np.vstack(yf_l)
    Z_test, X_test, Y_test = np.vstack(zt_l), np.vstack(xt_l), np.vstack(yt_l)
    _, fc_emp = _empirical_cov_and_fc(Z_test)
    fclag_emp = _empirical_lag_fc(X_test, Y_test)
    M_pr = expm(J_g * spec.tr_sec) if spec.use_msc_prior else None
    S0_pr = S0_g if spec.use_msc_prior else None

    outs = {
        "empirical_cov_carryforward": fit_and_predict_empirical_cov(Z_fit),
        "ledoit_wolf_cov_carryforward": fit_and_predict_ledoit_wolf(Z_fit),
        "var1_diag_q": fit_and_predict_var1_diag_q(Z_fit, X_fit, Y_fit, spec.tr_sec, C0, M_pr, spec.ridge_alpha),
        "var1_full_noise_q": fit_and_predict_var1_full_q(Z_fit, X_fit, Y_fit, spec.tr_sec, C0, M_pr, S0_pr, spec.ridge_alpha, spec.cov_shrink),
        "mou_ec_diag_q": fit_and_predict_mou_ec_diag_q(Z_fit, X_fit, Y_fit, spec.tr_sec, C0, M_pr, S0_pr, spec.ridge_alpha, spec.cov_shrink),
        "mindy": fit_and_predict_mindy(Z_fit, X_fit, Y_fit, spec.tr_sec, seed=MINDY_ROLLOUT_SEED),
        "two_timescale_cayley_smith_mou": fit_and_predict_two_timescale_mou(Z_fit, X_fit, Y_fit, spec.tr_sec, C0, M_pr, S0_pr, spec.ridge_alpha, spec.cov_shrink),
    }
    res = {}
    for m in ALL_7_MODELS:
        o = outs[m]
        res[m] = {
            **_eval_7_readouts(o["fc0"], o["fc_lag"], fc_emp, fclag_emp),
            "psd_clip_energy_frac": round(float(o["psd_clip_energy_frac"]), 6),
            "fit_sec": round(float(o["fit_sec"]), 4),
            "strict_stable": bool(o["strict_stable"]),
        }
    return spec.arm_key, res


def _fp_worker(task: FingerprintSubjectTask) -> dict[str, Any]:
    C0 = _CTX["C0"]
    iu, ju = np.triu_indices(200, k=1)
    mask_off = ~np.eye(200, dtype=bool)
    per_ses = []
    for s_idx, p_list in enumerate((task.ses1_paths, task.ses2_paths)):
        Z, X, Y = _load_standardized_frames([Path(p) for p in p_list], 200, 1)
        outs = {
            "empirical_cov_carryforward": fit_and_predict_empirical_cov(Z),
            "ledoit_wolf_cov_carryforward": fit_and_predict_ledoit_wolf(Z),
            "var1_full_noise_q": fit_and_predict_var1_full_q(Z, X, Y, task.tr_sec, C0, None, None, 0.45, 0.10),
            "two_timescale_cayley_smith_mou": fit_and_predict_two_timescale_mou(Z, X, Y, task.tr_sec, C0, None, None, 0.45, 0.10),
        }
        pack: dict[str, Any] = {}
        for m, o in outs.items():
            fc_v = o["fc0"][iu, ju].astype(np.float32)
            p_v = (o["param_matrix"][iu, ju] if m.endswith("carryforward") else o["param_matrix"][mask_off]).astype(np.float32)
            ent: dict[str, Any] = {"fc0_vec": fc_v, "param_vec": p_v}
            if "subtr_L0_off" in o:
                l0 = o["subtr_L0_off"][iu, ju].astype(np.float32)
                jv = np.concatenate([(p_v - p_v.mean()) / (float(p_v.std()) + 1e-12), (l0 - l0.mean()) / (float(l0.std()) + 1e-12)])
                ent["joint_vec"] = jv.astype(np.float32)
            pack[m] = ent
        per_ses.append(pack)
    return {"cohort_key": task.cohort_key, "subject": task.subject, "ses1": per_ses[0], "ses2": per_ses[1]}


def main() -> None:
    t0 = time.perf_counter()
    prior = fit_msc_group_mou_prior()
    C0, J_g, S0_g = prior["C0_200"], prior["J_group"], prior["Sigma0_group"]
    arms = build_25_arm_inventory()
    fp_meta, fp_tasks = build_fingerprinting_tasks()
    locked_sa = json.loads(Path("results/benchmarks/suite_a_vbt_baselines.json").read_text(encoding="utf-8"))

    per_arm: dict[str, Any] = {}
    fp_res: dict[str, dict[str, Any]] = {k: {} for k in fp_meta}
    n_workers = min(12, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_w, initargs=(C0, J_g, S0_g)) as ex:
        for fut in as_completed([ex.submit(_arm_worker, a) for a in arms]):
            k, v = fut.result()
            per_arm[k] = v
        for fut in as_completed([ex.submit(_fp_worker, t) for t in fp_tasks]):
            r = fut.result()
            fp_res[r["cohort_key"]][r["subject"]] = r

    summary_25 = {}
    for m in ALL_7_MODELS:
        ml = [per_arm[a.arm_key][m] for a in arms]
        lag_vals = [x["heldout_fc_lag_r"] for x in ml if x["heldout_fc_lag_r"] is not None]
        asym_vals = [x["heldout_fc_lag_asym_r"] for x in ml if x["heldout_fc_lag_asym_r"] is not None]
        n_pass = sum(1 for x in ml if x["gate_pass_static"])
        summary_25[m] = {
            "heldout_fc0_r": _agg_stats([x["heldout_fc0_r"] for x in ml]),
            "homotopic_mae": _agg_stats([x["homotopic_mae"] for x in ml]),
            "heldout_fc_lag_r": _agg_stats(lag_vals) if lag_vals else None,
            "heldout_fc_lag_asym_r": _agg_stats(asym_vals) if asym_vals else None,
            "psd_clip_energy_frac": _agg_stats([x["psd_clip_energy_frac"] for x in ml]),
            "fit_sec": _agg_stats([x["fit_sec"] for x in ml]),
            "n_arms_pass_static_gate": f"{n_pass}/{len(arms)}",
            "is_dynamical_generative": bool(lag_vals),
            "is_continuous_time": m in ("mou_ec_diag_q", "mindy", "two_timescale_cayley_smith_mou"),
        }

    fp_cohorts: dict[str, Any] = {}
    ckeys = list(fp_meta.keys())
    weights = np.array([fp_meta[k]["n_subjects"] for k in ckeys], dtype=np.float64)
    for ck in ckeys:
        subs = fp_meta[ck]["subjects"]
        c_res = fp_res[ck]
        m_fp: dict[str, Any] = {}
        for m in ("empirical_cov_carryforward", "ledoit_wolf_cov_carryforward", "var1_full_noise_q", "two_timescale_cayley_smith_mou"):
            m_fc = _compute_fingerprint_metrics(
                np.stack([c_res[s]["ses1"][m]["fc0_vec"] for s in subs]),
                np.stack([c_res[s]["ses2"][m]["fc0_vec"] for s in subs]),
            )
            m_par = _compute_fingerprint_metrics(
                np.stack([c_res[s]["ses1"][m]["param_vec"] for s in subs]),
                np.stack([c_res[s]["ses2"][m]["param_vec"] for s in subs]),
            )
            ent = {"id_acc_fc0": m_fc["id_acc"], "id_acc_params": m_par["id_acc"], "delta_r_params": m_par["delta_r"]}
            if "joint_vec" in c_res[subs[0]]["ses1"][m]:
                m_j = _compute_fingerprint_metrics(
                    np.stack([c_res[s]["ses1"][m]["joint_vec"] for s in subs]),
                    np.stack([c_res[s]["ses2"][m]["joint_vec"] for s in subs]),
                )
                ent["id_acc_joint"] = m_j["id_acc"]
                ent["delta_r_joint"] = m_j["delta_r"]
            m_fp[m] = ent
        for m in ("var1_diag_q", "mou_ec_diag_q", "mindy"):
            ref_m = locked_sa["subject_identifiability"]["cohorts"][ck]["models"][m]
            m_fp[m] = {
                "id_acc_fc0": ref_m["id_acc_fc0"],
                "id_acc_params": ref_m["id_acc_params"],
                "delta_r_params": ref_m["params"]["delta_r"],
            }
        fp_cohorts[ck] = {"n_subjects": len(subs), "models": m_fp}

    fp_summary: dict[str, Any] = {}
    for m in ALL_7_MODELS:
        af = [fp_cohorts[k]["models"][m]["id_acc_fc0"] for k in ckeys]
        ap = [fp_cohorts[k]["models"][m]["id_acc_params"] for k in ckeys]
        ent = {
            "macro_id_acc_fc0": round(float(np.mean(af)), 4),
            "weighted_id_acc_fc0": round(float(np.average(af, weights=weights)), 4),
            "macro_id_acc_params": round(float(np.mean(ap)), 4),
            "weighted_id_acc_params": round(float(np.average(ap, weights=weights)), 4),
        }
        if "id_acc_joint" in fp_cohorts[ckeys[0]]["models"][m]:
            aj = [fp_cohorts[k]["models"][m]["id_acc_joint"] for k in ckeys]
            ent["macro_id_acc_joint"] = round(float(np.mean(aj)), 4)
            ent["weighted_id_acc_joint"] = round(float(np.average(aj, weights=weights)), 4)
        fp_summary[m] = ent

    report = {
        "audit": "Audit 2: Stronger Suite A Baseline Opponents (7 Models x 25 Arms + n=76 Fingerprinting)",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "summary_25_arms": summary_25,
        "fingerprinting_summary": fp_summary,
        "fingerprinting_cohorts": fp_cohorts,
        "per_arm": {a.arm_key: per_arm[a.arm_key] for a in arms},
    }
    out = Path("results/v8_audit/suite_a_stronger_opponents.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Audit 2] Done in {report['elapsed_sec']}s -> {out}", flush=True)
    for m in ALL_7_MODELS:
        s = summary_25[m]
        f = fp_summary[m]
        lag_s = f"{s['heldout_fc_lag_r']['mean']:.4f}" if s["heldout_fc_lag_r"] else "N/A   "
        asy_s = f"{s['heldout_fc_lag_asym_r']['mean']:.4f}" if s["heldout_fc_lag_asym_r"] else "N/A   "
        j_s = f" (Joint {100*f['macro_id_acc_joint']:.1f}%)" if "macro_id_acc_joint" in f else ""
        print(
            f"  {m:32s} | FC0={s['heldout_fc0_r']['mean']:.4f} | Homo={s['homotopic_mae']['mean']:.4f} "
            f"| Lag={lag_s} | Asym={asy_s} | Clip={s['psd_clip_energy_frac']['mean']:.4f} "
            f"| ID={100*f['macro_id_acc_params']:.1f}%{j_s}",
            flush=True,
        )


if __name__ == "__main__":
    main()
