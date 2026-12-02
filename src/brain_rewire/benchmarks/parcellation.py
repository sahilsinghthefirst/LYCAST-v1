from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from brain_rewire.data.adapters import (
    MOUBaseline,
    _empirical_cov_and_fc,
    evaluate_mou_adapter_heldout,
    fit_mou_generator_and_input_cov,
)
from brain_rewire.data.atlas import (
    CAST_SUBJECTS,
    DS006693_TR_SEC,
    VolumetricSchaefer200Atlas,
    fetch_mica_mics_group_c0,
    get_ds006693_arm_parcels,
)
from brain_rewire.lyapunov.mou_cayley_smith import solve_continuous_lyapunov_cayley_smith_numpy
from brain_rewire.stc.inversion import (
    V8CohortObservation,
    V8InversionConfig,
    V8NestedInverter,
    _circuit_edge_masks,
    compute_unbiased_redistribution_stats,
)
from brain_rewire.stc.operator import (
    V8OperatorConfig,
    V8Parameters,
    V8SegmentSpec,
    V8TwoStageSTCOperator,
    compute_linear_response_u_ext,
    drive_to_u_ext,
)


def build_schaefer200_to_100_mapping(
    atlas: VolumetricSchaefer200Atlas,
) -> tuple[np.ndarray, list[list[int]], list[str]]:
    coords = np.asarray(atlas.centroids_mni, dtype=np.float64)
    pnames = list(atlas.parcel_names)

    def _pair_hemi(start: int, end: int, hemi: str) -> tuple[list[list[int]], list[str]]:
        by_net: dict[str, list[int]] = {}
        for i in range(start, end):
            parts = pnames[i].split("_")
            by_net.setdefault(parts[2] if len(parts) >= 3 else "Unknown", []).append(i)
        groups, gnames, leftovers = [], [], []
        for net in sorted(by_net.keys()):
            pool = list(by_net[net])
            while len(pool) >= 2:
                a = pool.pop(0)
                b = pool.pop(int(np.argmin([float(np.linalg.norm(coords[a] - coords[x])) for x in pool])))
                groups.append([a, b])
                gnames.append(f"Coarse100_{hemi}_{net}_{len(groups)}")
            leftovers.extend(pool)
        while len(leftovers) >= 2:
            a = leftovers.pop(0)
            b = leftovers.pop(int(np.argmin([float(np.linalg.norm(coords[a] - coords[x])) for x in leftovers])))
            groups.append([a, b])
            gnames.append(f"Coarse100_{hemi}_Mixed_{len(groups)}")
        assert len(groups) == 50, f"Expected 50 coarse parcels in {hemi}, got {len(groups)}"
        return groups, gnames

    lh_g, lh_n = _pair_hemi(0, 100, "LH")
    rh_g, rh_n = _pair_hemi(100, 200, "RH")
    lh_cent = np.array([coords[g].mean(axis=0) for g in lh_g])
    rh_cent_mir = np.array([coords[g].mean(axis=0) for g in rh_g])
    rh_cent_mir[:, 0] *= -1.0
    used_rh: set[int] = set()
    rh_g_ord, rh_n_ord = [], []
    for li in range(50):
        best_r = min(
            (ri for ri in range(50) if ri not in used_rh),
            key=lambda ri: float(np.linalg.norm(lh_cent[li] - rh_cent_mir[ri])),
        )
        used_rh.add(best_r)
        rh_g_ord.append(rh_g[best_r])
        rh_n_ord.append(rh_n[best_r])

    groups, names = lh_g + rh_g_ord, lh_n + rh_n_ord
    P = np.zeros((100, 200), dtype=np.float64)
    for gi, idxs in enumerate(groups):
        P[gi, idxs] = 1.0 / float(len(idxs))
    return P, groups, names


def _aggregate_npz_to_100(path: Path, P: np.ndarray, frame_slice: tuple[float, float] | None = None) -> dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=True)
    ts100 = np.asarray(d["ts"], dtype=np.float64)[:, :200] @ P.T
    tmask = np.asarray(d["tmask"], dtype=bool)
    if frame_slice is not None:
        t_tot = len(tmask)
        s0, s1 = int(round(frame_slice[0] * t_tot)), int(round(frame_slice[1] * t_tot))
        ts100, tmask = ts100[s0:s1], tmask[s0:s1]
    valid = ts100[tmask]
    ts_z = (ts100 - valid.mean(axis=0, keepdims=True)) / np.maximum(valid.std(axis=0, keepdims=True), 1.0e-6)
    Z = ts_z[tmask]
    pm = tmask[:-1] & tmask[1:]
    X, Y = ts_z[:-1][pm], ts_z[1:][pm]
    _, fc0 = _empirical_cov_and_fc(Z)
    alff = np.maximum(np.var(valid, axis=0), 1.0e-12)
    xc, yc = X - X.mean(axis=0, keepdims=True), Y - Y.mean(axis=0, keepdims=True)
    c1 = (yc.T @ xc) / max(len(X) - 1, 1)
    fc1 = np.clip(c1 / np.outer(np.sqrt(np.maximum(np.var(yc, axis=0), 1.0e-12)), np.sqrt(np.maximum(np.var(xc, axis=0), 1.0e-12))), -1.0, 1.0)
    return {"Z": Z, "X": X, "Y": Y, "fc0": fc0, "alff": alff, "asym": 0.5 * (fc1 - fc1.T)}


def _map_fine_nodes_to_coarse(fine_nodes: list[int], groups: list[list[int]]) -> list[int]:
    fset = set(int(x) for x in fine_nodes)
    return sorted(gi for gi, idxs in enumerate(groups) if any(i in fset for i in idxs))


def _fit_coarse100_baseline(
    pre_paths: list[Path], tr_sec: float, P: np.ndarray, C0_100: np.ndarray, cohort: str, label: str
) -> tuple[MOUBaseline, dict[str, Any]]:
    zf, xf, yf, zt, xt, yt, za, xa, ya = [], [], [], [], [], [], [], [], []
    for p in pre_paths:
        f_h, t_h, a_h = _aggregate_npz_to_100(p, P, (0.0, 0.5)), _aggregate_npz_to_100(p, P, (0.5, 1.0)), _aggregate_npz_to_100(p, P, None)
        zf.append(f_h["Z"]); xf.append(f_h["X"]); yf.append(f_h["Y"])
        zt.append(t_h["Z"]); xt.append(t_h["X"]); yt.append(t_h["Y"])
        za.append(a_h["Z"]); xa.append(a_h["X"]); ya.append(a_h["Y"])
    base_cv, _, clip_cv = fit_mou_generator_and_input_cov(
        np.vstack(zf), np.vstack(xf), np.vstack(yf), tr_sec=tr_sec, C0=C0_100, ridge_alpha=0.35, cov_shrink=0.04
    )
    rep = evaluate_mou_adapter_heldout(
        subject=f"{label}_COARSE100", cohort=cohort, baseline=base_cv,
        Z_test=np.vstack(zt), X_test=np.vstack(xt), Y_test=np.vstack(yt),
        n_fit_frames=int(sum(len(z) for z in zf)), primary_edge=(12, 62), psd_clip_frac=clip_cv,
    )
    _, fc0_emp_test = _empirical_cov_and_fc(np.vstack(zt))
    sig0_mod = solve_continuous_lyapunov_cayley_smith_numpy(base_cv.J0, base_cv.Sigma_in0)
    s_mod = np.sqrt(np.maximum(np.diag(sig0_mod), 1.0e-12))
    fc0_mod = np.clip(sig0_mod / np.outer(s_mod, s_mod), -1.0, 1.0)
    h_idx = np.arange(50, dtype=int)
    homo_mae_100 = round(float(np.mean(np.abs(fc0_emp_test[h_idx, h_idx + 50] - fc0_mod[h_idx, h_idx + 50]))), 4)
    base_full, _, clip_full = fit_mou_generator_and_input_cov(
        np.vstack(za), np.vstack(xa), np.vstack(ya), tr_sec=tr_sec, C0=C0_100, ridge_alpha=0.35, cov_shrink=0.04
    )
    return base_full, {
        "n_rois": 100, "heldout_fc0_r": rep.heldout_whole_brain_fc0_r,
        "heldout_homotopic_mae": homo_mae_100, "heldout_fc_lag_r": rep.heldout_fc_lag_r,
        "psd_clip_energy_frac": round(float(clip_full), 6), "max_real_eig_J0": rep.max_real_eig_J0,
        "gate_pass": bool(rep.heldout_whole_brain_fc0_r >= 0.85 and homo_mae_100 <= 0.08 and clip_full <= 1e-4),
    }


def _eval_coarse_zeroshot(coh: V8CohortObservation, params: V8Parameters, op: V8TwoStageSTCOperator) -> dict[str, Any]:
    n = coh.baseline.n_rois
    triu = np.triu_indices(n, k=1)
    intra_m, cross_m = _circuit_edge_masks(n, triu, coh.get_active_nodes())
    tgt_m = intra_m | cross_m
    ev, pre = coh.eval_indices, coh.pre_indices
    c_len = max(max(ev), max(pre)) + 1
    p_null = V8Parameters(eta=0.0, alpha=0.0, beta=0.0, gamma=0.0, rho=0.5)
    tr_frz = op.rollout(coh.baseline, coh.segments[: c_len - 1], p_null, obs_u_ext=coh.obs_u_ext[:c_len], sample_tr_sec=coh.tr_sec, compute_lag_readouts=False)
    tr_mod = op.rollout(coh.baseline, coh.segments[: c_len - 1], params, obs_u_ext=coh.obs_u_ext[:c_len], sample_tr_sec=coh.tr_sec, compute_lag_readouts=False)

    obs_d = (coh.fc0_obs[ev].mean(axis=0) - coh.fc0_obs[pre].mean(axis=0))[triu]
    frz_d = (tr_frz.FC0[ev].mean(axis=0) - tr_frz.FC0[pre].mean(axis=0))[triu]
    prd_d = (tr_mod.FC0[ev].mean(axis=0) - tr_mod.FC0[pre].mean(axis=0))[triu]

    wb_p, wb_f = float(np.mean((obs_d - prd_d) ** 2)), float(np.mean((obs_d - frz_d) ** 2))
    tg_p, tg_f = float(np.mean((obs_d[tgt_m] - prd_d[tgt_m]) ** 2)), float(np.mean((obs_d[tgt_m] - frz_d[tgt_m]) ** 2))
    on, pn = obs_d - frz_d, prd_d - frz_d
    cos_w = float(np.dot(on, pn) / max(np.linalg.norm(on) * np.linalg.norm(pn), 1e-12))
    rstat = compute_unbiased_redistribution_stats(
        coh.fc0_obs[:c_len], coh.subject_fc0_obs[:, :c_len] if coh.subject_fc0_obs is not None else None,
        tr_frz.FC0, ev, pre, triu, intra_m, cross_m, True,
    )
    obs_rv, prd_rv = float(rstat["unbiased_var_intra"]), float(np.var(pn[intra_m])) if np.any(intra_m) else 0.0
    return {
        "n_rois": n, "wb_beats_frozen": bool(wb_p < wb_f - 1e-12),
        "wb_mse_pct_gain": round(100.0 * (wb_f - wb_p) / max(wb_f, 1e-12), 3),
        "tgt_beats_frozen": bool(tg_p < tg_f - 1e-12),
        "tgt_mse_pct_gain": round(100.0 * (tg_f - tg_p) / max(tg_f, 1e-12), 3),
        "obs_tgt_mean_dfc0": round(float(obs_d[tgt_m].mean()), 5),
        "pred_tgt_mean_dfc0": round(float(prd_d[tgt_m].mean()), 5),
        "tgt_sign_match": bool(np.sign(obs_d[tgt_m].mean()) == np.sign(prd_d[tgt_m].mean()) and abs(prd_d[tgt_m].mean()) > 1e-9),
        "cos_sim_wb": round(cos_w, 4),
        "redistr_beats_frozen": bool(abs(prd_rv - obs_rv) < abs(0.0 - obs_rv)),
    }


def run_parcellation_robustness(
    params_source_json: str | Path = "results/v8/e3/v8_e3_joint_inversion_report.json",
    output_path: str | Path = "results/benchmarks/parcellation_robustness.json",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    atlas = VolumetricSchaefer200Atlas()
    P, groups, _ = build_schaefer200_to_100_mapping(atlas)
    C0_200 = np.asarray(fetch_mica_mics_group_c0(scale=200)["C0_cortical"], dtype=np.float64)
    C0_100 = 0.5 * (P @ C0_200 @ P.T + (P @ C0_200 @ P.T).T)
    np.fill_diagonal(C0_100, 0.0)
    if float(C0_100.max()) > 0:
        C0_100 = C0_100 / float(C0_100.max())

    src_rep = json.loads(Path(params_source_json).read_text(encoding="utf-8"))
    j11_inv = src_rep.get("joint11_nested_inversion") or src_rep.get("joint7_nested_inversion")
    p_frozen = V8Parameters(**j11_inv["full_directed_params"])
    op_cfg = V8OperatorConfig()
    op = V8TwoStageSTCOperator(op_cfg, max_doubling_iters=24, tol=1.0e-10)
    ones100 = np.ones(100, dtype=np.float64)
    cohorts_report: dict[str, Any] = {}

    cast_root = Path("data/parcellated/ds002766")
    n_pre_w, n_cast_w, n_post_w = 6, 13, 10
    n_days = n_pre_w + n_cast_w + n_post_w
    cast_pre_all, l_sm1_200, sub_win_paths = [], set(), []
    for sub in CAST_SUBJECTS:
        sdir = cast_root / sub
        loc = json.loads((sdir / "precast_motor_localizer.json").read_text(encoding="utf-8"))
        l_sm1_200.update(int(x) for x in loc["schaefer200"]["left_sm1_hand_idx"])
        ps = sorted(sdir.glob("ses-*_schaefer200.npz"))
        pre_p = [p for p in ps if str(np.load(p, allow_pickle=True)["condition"]) == "pre"]
        cst_p = [p for p in ps if str(np.load(p, allow_pickle=True)["condition"]) == "cast"]
        pst_p = [p for p in ps if str(np.load(p, allow_pickle=True)["condition"]) == "post"]
        cast_pre_all.extend(pre_p)
        sub_win_paths.append(pre_p[-n_pre_w:] + cst_p[:n_cast_w] + pst_p[:n_post_w])

    base_cast, m_cast_base = _fit_coarse100_baseline(cast_pre_all, 2.2, P, C0_100, "ds002766", "cast_group")
    s_fc0, s_alff, s_asym = np.empty((len(CAST_SUBJECTS), n_days, 100, 100)), np.empty((len(CAST_SUBJECTS), n_days, 100)), np.empty((len(CAST_SUBJECTS), n_days, 100, 100))
    for si, wps in enumerate(sub_win_paths):
        aggs = [_aggregate_npz_to_100(p, P) for p in wps]
        al0 = np.maximum(np.mean([a["alff"] for a in aggs[:n_pre_w]], axis=0), 1e-12)
        for ti, a in enumerate(aggs):
            s_fc0[si, ti], s_alff[si, ti], s_asym[si, ti] = a["fc0"], a["alff"] / al0 * base_cast.theta, a["asym"]
    t_cast_100 = _map_fine_nodes_to_coarse(sorted(l_sm1_200), groups)
    drv_c = np.zeros(100)
    drv_c[t_cast_100] = -0.65
    u_cast = drive_to_u_ext(drv_c)
    segs_c, obs_c = [], [ones100]
    for t in range(n_days - 1):
        u_nx = u_cast if (n_pre_w <= t + 1 < n_pre_w + n_cast_w) else ones100
        segs_c.append(V8SegmentSpec(1.0, u_nx, "continuous"))
        obs_c.append(u_nx)
    coh_cast_100 = V8CohortObservation(
        cohort_id="ds002766_cast_100", baseline=base_cast, segments=segs_c,
        eval_indices=list(range(n_pre_w + 6, n_pre_w + n_cast_w)), pre_indices=list(range(n_pre_w)),
        fc0_obs=s_fc0.mean(axis=0), alff_obs=s_alff.mean(axis=0), fc_lag_asym_obs=s_asym.mean(axis=0),
        obs_u_ext=obs_c, has_active_obs_drive=True, subject_fc0_obs=s_fc0, subject_alff_obs=s_alff,
        subject_fc_lag_asym_obs=s_asym, target_nodes=t_cast_100, tr_sec=2.2, n_effective_scans=21,
    )
    cohorts_report["ds002766_cast"] = {"baseline_100": m_cast_base, "zeroshot_100": _eval_coarse_zeroshot(coh_cast_100, p_frozen, op)}

    d6_root = Path("data/v6_parcellated/ds006693")
    d6_man = json.loads((d6_root / "manifest_ds006693.json").read_text(encoding="utf-8"))
    ofc_p = get_ds006693_arm_parcels(atlas)

    def _build_d6_100(arm: str, cond: str) -> tuple[V8CohortObservation, dict[str, Any]]:
        roles = ("active_CS_D1", "active_SC_D2") if cond == "active" else ("sham_SS_D1", "sham_SS_D2")
        subs = []
        for rec in d6_man.get("subjects", []):
            if not rec.get("qc_pass", False) or (arm != "all" and rec.get("group") != arm):
                continue
            sub = rec["subject"]
            p0 = d6_root / sub / "ses-D0_schaefer200.npz"
            pps = sorted(d6_root / sub / f"{s}_schaefer200.npz" for s, si in rec.get("sessions", {}).items() if si.get("role") in roles and (d6_root / sub / f"{s}_schaefer200.npz").exists())
            if p0.exists() and pps:
                subs.append((p0, pps))
        b100, mb = _fit_coarse100_baseline([p0 for p0, _ in subs], DS006693_TR_SEC, P, C0_100, "ds006693", f"{arm}_{cond}")
        ns = len(subs)
        sfc, sal, sas = np.empty((ns, 3, 100, 100)), np.empty((ns, 3, 100)), np.empty((ns, 3, 100, 100))
        for si, (p0, pps) in enumerate(subs):
            a0, ap = _aggregate_npz_to_100(p0, P), [_aggregate_npz_to_100(pp, P) for pp in pps]
            for ti in (0, 1):
                sfc[si, ti], sal[si, ti], sas[si, ti] = a0["fc0"], b100.theta, a0["asym"]
            sfc[si, 2] = np.mean([x["fc0"] for x in ap], axis=0)
            sal[si, 2] = np.mean([x["alff"] for x in ap], axis=0) / np.maximum(a0["alff"], 1e-12) * b100.theta
            sas[si, 2] = np.mean([x["asym"] for x in ap], axis=0)
        if arm == "aOFC":
            tms_100 = _map_fine_nodes_to_coarse(ofc_p["aOFC"]["tms_spread_parcels"], groups)
            circ_100 = _map_fine_nodes_to_coarse(ofc_p["aOFC"]["circuit_parcels"], groups)
        else:
            tms_100 = _map_fine_nodes_to_coarse(sorted(set(ofc_p["aOFC"]["tms_spread_parcels"]) | set(ofc_p["pOFC"]["tms_spread_parcels"])), groups)
            circ_100 = _map_fine_nodes_to_coarse(sorted(set(ofc_p["aOFC"]["circuit_parcels"]) | set(ofc_p["pOFC"]["circuit_parcels"])), groups)
        b_st = np.zeros(100)
        b_st[tms_100] = -1.0
        u_a, _ = compute_linear_response_u_ext(b100, b_st, kappa_stim=0.55)
        segs = [V8SegmentSpec(20.0 / (24.0 * 60.0), u_a, "continuous"), V8SegmentSpec(15.0 / (24.0 * 60.0), ones100, "continuous")]
        return V8CohortObservation(
            cohort_id=f"ds006693_{arm}_{cond}_100", baseline=b100, segments=segs, eval_indices=[2], pre_indices=[0],
            fc0_obs=sfc.mean(axis=0), alff_obs=sal.mean(axis=0), fc_lag_asym_obs=sas.mean(axis=0),
            obs_u_ext=[ones100] * 3, has_active_obs_drive=False, subject_fc0_obs=sfc, subject_alff_obs=sal,
            subject_fc_lag_asym_obs=sas, target_nodes=circ_100, tr_sec=DS006693_TR_SEC, n_effective_scans=ns,
        ), mb

    coh_aofc_100, m_aofc = _build_d6_100("aOFC", "active")
    coh_sham_100, m_sham = _build_d6_100("all", "sham")
    inv_100 = V8NestedInverter(op_config=op_cfg, inv_config=V8InversionConfig(n_workers=4, n_bootstrap=0, max_nfev_per_start=16), tol=1.0e-10)
    res_sham_100 = inv_100.invert([coh_sham_100], run_bootstrap=False)
    cohorts_report["ds006693_aOFC_cTBS"] = {"baseline_100": m_aofc, "zeroshot_100": _eval_coarse_zeroshot(coh_aofc_100, p_frozen, op)}
    cohorts_report["ds006693_double_blind_sham_cTBS"] = {
        "baseline_100": m_sham, "winner_ebic_100": res_sham_100.winner_ebic, "winner_bic_100": res_sham_100.winner_bic,
        "M5_delta_chi2_100": round(res_sham_100.models["M5_Unified_Directed_STC"].delta_chi2_vs_null, 4),
        "zero_synaptic_false_alarm_100": bool(res_sham_100.winner_ebic in ("M0_Null", "M1_Gain_Only")),
        "zero_total_false_alarm_100": bool(res_sham_100.winner_ebic == "M0_Null"),
    }

    d4_root = Path("data/v8_parcellated/ds004021")
    d4_man = json.loads((d4_root / "ingest_qc_manifest.json").read_text(encoding="utf-8"))
    e2_v8 = json.loads(Path("results/v8/e2/v8_e2_adapters_report.json").read_text(encoding="utf-8"))
    t4_100 = _map_fine_nodes_to_coarse(e2_v8["arms"]["ds004021/visuomotor_adapt"]["target_nodes"], groups)
    runs4 = ["ses-01_rest_run-01", "ses-01_rest_run-02", "ses-01_rest_run-03", "ses-02_rest_run-01", "ses-02_rest_run-02", "ses-02_rest_run-03"]
    subs4 = [
        [d4_root / rec["subject"] / f"{r}_schaefer200.npz" for r in runs4]
        for rec in d4_man.get("subjects", [])
        if rec.get("qc_pass_all_runs", False) and all((d4_root / rec["subject"] / f"{r}_schaefer200.npz").exists() for r in runs4)
    ]
    b4_100, m4_base = _fit_coarse100_baseline([ps[0] for ps in subs4], 2.0, P, C0_100, "ds004021", "visuomotor_adapt")
    ns4 = len(subs4)
    sfc4, sal4, sas4 = np.empty((ns4, 6, 100, 100)), np.empty((ns4, 6, 100)), np.empty((ns4, 6, 100, 100))
    for si, ps in enumerate(subs4):
        aggs = [_aggregate_npz_to_100(p, P) for p in ps]
        al0 = np.maximum(aggs[0]["alff"], 1e-12)
        for ti, a in enumerate(aggs):
            sfc4[si, ti], sal4[si, ti], sas4[si, ti] = a["fc0"], a["alff"] / al0 * b4_100.theta, a["asym"]
    drv4 = np.zeros(100)
    drv4[t4_100] = +0.45
    u4 = drive_to_u_ext(drv4)
    segs4 = [
        V8SegmentSpec(0.75 / 24.0, u4, "continuous"), V8SegmentSpec(0.50 / 24.0, ones100, "continuous"),
        V8SegmentSpec(22.5 / 24.0, ones100, "continuous"), V8SegmentSpec(0.75 / 24.0, u4, "continuous"),
        V8SegmentSpec(0.50 / 24.0, ones100, "continuous"),
    ]
    coh_4021_100 = V8CohortObservation(
        cohort_id="ds004021_visuomotor_adapt_100", baseline=b4_100, segments=segs4, eval_indices=[1, 4], pre_indices=[0],
        fc0_obs=sfc4.mean(axis=0), alff_obs=sal4.mean(axis=0), fc_lag_asym_obs=sas4.mean(axis=0),
        obs_u_ext=[ones100] * 6, has_active_obs_drive=False, subject_fc0_obs=sfc4, subject_alff_obs=sal4,
        subject_fc_lag_asym_obs=sas4, target_nodes=t4_100, tr_sec=2.0, n_effective_scans=ns4 * 2,
    )
    cohorts_report["ds004021_visuomotor_adapt"] = {"baseline_100": m4_base, "zeroshot_100": _eval_coarse_zeroshot(coh_4021_100, p_frozen, op)}

    report = {
        "benchmark": "Phase_4_2_Parcellation_Resolution_Robustness",
        "coarse_resolution": "100_parcel_Yeo7_network_homotopic_aggregation",
        "fine_reference": "Schaefer-200",
        "frozen_params_used": p_frozen.model_dump(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "cohorts": cohorts_report,
        "summary": {
            "all_4_coarse100_baselines_pass": all(v["baseline_100"]["gate_pass"] for v in cohorts_report.values()),
            "min_coarse100_fc0_r": min(v["baseline_100"]["heldout_fc0_r"] for v in cohorts_report.values()),
            "max_coarse100_psd_clip": max(v["baseline_100"]["psd_clip_energy_frac"] for v in cohorts_report.values()),
            "sham_cTBS_zero_synaptic_fa_100": cohorts_report["ds006693_double_blind_sham_cTBS"]["zero_synaptic_false_alarm_100"],
            "active_3_sign_matches": f"{sum(1 for k in ('ds002766_cast', 'ds006693_aOFC_cTBS', 'ds004021_visuomotor_adapt') if cohorts_report[k]['zeroshot_100']['tgt_sign_match'])}/3",
        },
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[Parcellation-100] SUMMARY:", json.dumps(report["summary"], indent=2), flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 4.2 Parcellation-Resolution Robustness Check.")
    ap.add_argument("--params-json", default="results/v8/e3/v8_e3_joint_inversion_report.json")
    ap.add_argument("--out", default="results/benchmarks/parcellation_robustness.json")
    args = ap.parse_args()
    run_parcellation_robustness(args.params_json, args.out)
