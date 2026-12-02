from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from brain_rewire.data.atlas import (
    CAST_SUBJECTS,
    DS000201_TR_SEC,
    DS001408_T4P4_MNI,
    DS001408_TARGET_RADIUS_MM,
    DS001927_TR_SEC,
    DS003037_DLPFC_MNI,
    DS003037_TARGET_RADIUS_MM,
    DS004021_VISUOMOTOR_SEEDS_MNI,
    DS005598_TR_SEC,
    DS006693_TR_SEC,
    DS007022_TR_SEC,
    DS008064_TR_SEC,
    MSC_FALSE_ALARM_CONTROL_SUBJECTS,
    MSC_TR_SEC,
    SCHAEFER200_BILATERAL_SOMMOT,
    VolumetricSchaefer200Atlas,
    _spread_from_mni,
    fetch_mica_mics_group_c0,
    get_ds006693_arm_parcels,
    get_v7_external_target_parcels,
)
from brain_rewire_v9.baselines import (
    NormativeReference,
    build_healthy_normative_reference,
    calibrate_rtm_gamma_on_controls,
    compute_cohort_rtm_reference_per_subject,
    compute_or_load_raw_prescan_stats,
    fit_group_eb_cohort_twins,
    predict_rtm_delta_fc0,
)
from brain_rewire_v9.guards import assert_no_leaked_msc_subjects, assert_not_external_cohort
from brain_rewire_v9.inversion import V9CohortObservation
from brain_rewire_v9.operator import (
    V9Baseline,
    V9SegmentSpec,
    build_structural_gate_matrix,
    compute_linear_response_u_ext,
    drive_to_u_ext,
)

V9_UNIVERSAL_KAPPA_0: float = 0.50


@dataclass
class V9AtlasBuildConfig:
    kappa_0: float = V9_UNIVERSAL_KAPPA_0
    structural_floor_eps: float = 0.05
    c_norm: float = 0.0
    rtm_target: str = "loo_cohort"
    eb_shrinkage_power: float = 1.0
    spectral_parity: bool = False
    focal_resolvent_damping: float = 0.0
    use_ds005598_task_map: bool = False
    cache_dir: Path = Path("results/v9_dev/_eb_cache")


def _stim_u_ext(
    baseline: V9Baseline,
    b_stim_signed: np.ndarray,
    kappa_0: float,
    is_focal_neuromod: bool,
    resolvent_damping: float = 0.0,
) -> np.ndarray:
    b = np.asarray(b_stim_signed, dtype=np.float64)
    if is_focal_neuromod:
        u, _ = compute_linear_response_u_ext(
            baseline, b, kappa_stim=abs(float(kappa_0)), resolvent_damping=resolvent_damping
        )
        return u
    max_b = float(np.max(np.abs(b)))
    drv = (b / max(max_b, 1.0e-12)) * abs(float(kappa_0)) if max_b > 1.0e-12 else np.zeros_like(b)
    return drive_to_u_ext(drv)


def _frozen_j0_circuit_nodes(
    baseline: V9Baseline,
    spread_nodes: list[int],
    polarity: float,
    min_circuit_size: int = 12,
    resolvent_damping: float = 0.0,
) -> list[int]:
    sp = sorted(set(int(x) for x in spread_nodes))
    if len(sp) >= 4:
        return sp
    b = np.zeros(baseline.n_rois, dtype=np.float64)
    b[sp] = float(polarity) if abs(polarity) > 0 else 1.0
    _, dx = compute_linear_response_u_ext(baseline, b, kappa_stim=0.5, resolvent_damping=resolvent_damping)
    top_k = [int(i) for i in np.argsort(-np.abs(dx))[:min_circuit_size]]
    return sorted(set(sp) | set(top_k))


def _bilateral_hand_sommot_nodes(atlas: VolumetricSchaefer200Atlas) -> list[int]:
    xyz_lh = np.array([-38.0, -22.0, 56.0], dtype=np.float64)
    xyz_rh = np.array([+38.0, -22.0, 56.0], dtype=np.float64)
    lh = [int(i) for i in np.flatnonzero(np.linalg.norm(atlas.centroids_mni - xyz_lh[None, :], axis=1) <= 20.0) if i < 100]
    rh = [int(i) for i in np.flatnonzero(np.linalg.norm(atlas.centroids_mni - xyz_rh[None, :], axis=1) <= 20.0) if i >= 100]
    return sorted(set(lh + rh) & set(SCHAEFER200_BILATERAL_SOMMOT))


def _schaefer_network_indices(atlas: VolumetricSchaefer200Atlas) -> dict[str, list[int]]:
    names = atlas.parcel_names
    return {
        "LH_SomMot": [i for i, n in enumerate(names) if "LH_SomMot_" in n],
        "RH_SomMot": [i for i, n in enumerate(names) if "RH_SomMot_" in n],
        "LH_DorsAttn": [i for i, n in enumerate(names) if "LH_DorsAttn_" in n],
        "RH_DorsAttn": [i for i, n in enumerate(names) if "RH_DorsAttn_" in n],
        "LH_Vis": [i for i, n in enumerate(names) if "LH_Vis_" in n],
        "RH_Vis": [i for i, n in enumerate(names) if "RH_Vis_" in n],
        "Limbic_OFC": [i for i, n in enumerate(names) if "_OFC_" in n],
    }


def _attach_rtm(
    coh: V9CohortObservation,
    subject_fc0_pre: np.ndarray,
    subject_rhos: np.ndarray,
    normative: NormativeReference,
    rtm_target: str,
) -> V9CohortObservation:
    if rtm_target == "off" or normative.gamma_rtm <= 0.0:
        coh.subject_fc0_rtm_pred = np.zeros_like(subject_fc0_pre)
        coh.fc0_rtm_pred = np.zeros((200, 200), dtype=np.float64)
        return coh
    refs = compute_cohort_rtm_reference_per_subject(subject_fc0_pre, normative.fc0_norm_mean, rtm_target=rtm_target)
    preds = np.stack(
        [predict_rtm_delta_fc0(subject_fc0_pre[s], float(subject_rhos[s]), refs[s], normative.gamma_rtm) for s in range(len(subject_rhos))],
        axis=0,
    )
    coh.subject_fc0_rtm_pred = preds
    coh.fc0_rtm_pred = preds.mean(axis=0)
    return coh


def _discover_ds002766() -> dict[str, Any]:
    root = Path("data/parcellated/ds002766")
    n_pre_w, n_cast_w, n_post_w = 6, 13, 10
    pre_paths_list, win_paths_list, ckeys = [], [], []
    l_sm1_union: set[int] = set()
    for sub in CAST_SUBJECTS:
        sdir = root / sub
        loc = json.loads((sdir / "precast_motor_localizer.json").read_text(encoding="utf-8"))
        l_sm1_union.update(int(x) for x in loc["schaefer200"]["left_sm1_hand_idx"])
        pre_p, cast_p, post_p = [], [], []
        for p in sorted(sdir.glob("ses-*_schaefer200.npz")):
            cond = str(np.load(p, allow_pickle=True)["condition"])
            if cond == "pre":
                pre_p.append(p)
            elif cond == "cast":
                cast_p.append(p)
            elif cond == "post":
                post_p.append(p)
        pre_paths_list.append(pre_p[-n_pre_w:])
        win_paths_list.append(pre_p[-n_pre_w:] + cast_p[:n_cast_w] + post_p[:n_post_w])
        ckeys.append(("ds002766", sub))
    return {
        "pre_paths": pre_paths_list, "win_paths": win_paths_list, "ckeys": ckeys,
        "l_sm1_union": sorted(l_sm1_union), "n_pre_w": n_pre_w, "n_cast_w": n_cast_w, "n_post_w": n_post_w,
    }


def _discover_ds007022(arms: tuple[str, ...]) -> dict[str, Any]:
    root = Path("data/parcellated/ds007022")
    sessions = ("ses-0", "ses-1", "ses-2", "ses-3", "ses-4", "ses-5")
    pre_paths, all_paths, ckeys = [], [], []
    for grp in arms:
        gdir = root / grp
        if not gdir.exists():
            continue
        for sdir in sorted(p for p in gdir.iterdir() if p.is_dir()):
            ses_p = [sdir / f"{s}_schaefer200.npz" for s in sessions]
            if all(p.exists() for p in ses_p):
                pre_paths.append([ses_p[0]])
                all_paths.append(ses_p)
                ckeys.append(("ds007022", f"{grp}_{sdir.name}"))
    return {"pre_paths": pre_paths, "all_paths": all_paths, "ckeys": ckeys}


def _discover_scidata2025(arms: tuple[str, ...]) -> dict[str, Any]:
    root = Path("data/parcellated/scidata2025_rtms")
    man = json.loads((root / "manifest_scidata2025.json").read_text(encoding="utf-8"))
    pre_paths, post_paths, recs, ckeys = [], [], [], []
    for rec in man.get("subjects", []):
        if rec.get("arm") not in arms:
            continue
        sub = rec["subject"]
        p0, p1 = root / sub / "pre_schaefer200.npz", root / sub / "post_schaefer200.npz"
        if p0.exists() and p1.exists():
            pre_paths.append([p0])
            post_paths.append(p1)
            recs.append(rec)
            ckeys.append(("scidata2025", sub))
    return {"pre_paths": pre_paths, "post_paths": post_paths, "recs": recs, "ckeys": ckeys}


def _discover_ds006693(arm: str, condition: str) -> dict[str, Any]:
    root = Path("data/v6_parcellated/ds006693")
    man = json.loads((root / "manifest_ds006693.json").read_text(encoding="utf-8"))
    target_roles = ("active_CS_D1", "active_SC_D2") if condition == "active_ctbs" else ("sham_SS_D1", "sham_SS_D2")
    pre_paths, post_lists, ckeys = [], [], []
    for rec in man.get("subjects", []):
        if not rec.get("qc_pass", False):
            continue
        if arm != "all" and rec.get("group") != arm:
            continue
        sub = rec["subject"]
        p0 = root / sub / "ses-D0_schaefer200.npz"
        posts = sorted(
            root / sub / f"{ses}_schaefer200.npz"
            for ses, si in rec.get("sessions", {}).items()
            if si.get("role") in target_roles and (root / sub / f"{ses}_schaefer200.npz").exists()
        )
        if p0.exists() and posts:
            pre_paths.append([p0])
            post_lists.append(posts)
            ckeys.append(("ds006693", sub))
    return {"pre_paths": pre_paths, "post_lists": post_lists, "ckeys": ckeys}


def _discover_ds005598(paradigm: str) -> dict[str, Any]:
    root = Path("data/v6_parcellated/ds005598")
    man = json.loads((root / "manifest_ds005598.json").read_text(encoding="utf-8"))
    pre_r, post_r = (
        ("ses-01_RLbaseline", "ses-01_RLlearning")
        if paradigm == "reward_motor"
        else ("ses-02_rightbaseline", "ses-02_rightlearning")
    )
    pre_paths, post_paths, rest_paths, ckeys = [], [], [], []
    for rec in man.get("subjects", []):
        if not rec.get("qc_pass", False):
            continue
        sub = rec["subject"]
        p0 = root / sub / f"{pre_r}_schaefer200.npz"
        p1 = root / sub / f"{post_r}_schaefer200.npz"
        pr = root / sub / "ses-01_rest_schaefer200.npz"
        if p0.exists() and p1.exists():
            pre_paths.append([p0])
            post_paths.append(p1)
            rest_paths.append(pr if pr.exists() else p0)
            ckeys.append(("ds005598", sub))
    return {"pre_paths": pre_paths, "post_paths": post_paths, "rest_paths": rest_paths, "ckeys": ckeys}


def _discover_paired(
    family: str, root: Path, manifest_path: Path, pre_run: str, post_run: str,
    arm_filter: str | None = None, require_all_runs: bool = False,
) -> dict[str, Any]:
    assert_not_external_cohort(root)
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    pre_paths, post_paths, ckeys = [], [], []
    for rec in man.get("subjects", []):
        qc_ok = rec.get("qc_pass_all_runs", False) if require_all_runs else rec.get("qc_pass", False)
        if not qc_ok:
            continue
        if arm_filter is not None and rec.get("arm") != arm_filter:
            continue
        sub = rec["subject"]
        p0 = root / sub / f"{pre_run}_schaefer200.npz"
        p1 = root / sub / f"{post_run}_schaefer200.npz"
        if p0.exists() and p1.exists():
            pre_paths.append([p0])
            post_paths.append(p1)
            ckeys.append((family, sub))
    return {"pre_paths": pre_paths, "post_paths": post_paths, "ckeys": ckeys}


def _discover_ds004021() -> dict[str, Any]:
    root = Path("data/v8_parcellated/ds004021")
    man = json.loads((root / "ingest_qc_manifest.json").read_text(encoding="utf-8"))
    runs = [
        "ses-01_rest_run-01", "ses-01_rest_run-02", "ses-01_rest_run-03",
        "ses-02_rest_run-01", "ses-02_rest_run-02", "ses-02_rest_run-03",
    ]
    pre_paths, all_paths, ckeys = [], [], []
    for rec in man.get("subjects", []):
        if not rec.get("qc_pass_all_runs", False):
            continue
        sub = rec["subject"]
        ps = [root / sub / f"{r}_schaefer200.npz" for r in runs]
        if all(p.exists() for p in ps):
            pre_paths.append([ps[0]])
            all_paths.append(ps)
            ckeys.append(("ds004021", sub))
    return {"pre_paths": pre_paths, "all_paths": all_paths, "ckeys": ckeys}


def _discover_msc_patch3() -> dict[str, Any]:
    root = Path("data/parcellated/ds000224")
    subs = list(MSC_FALSE_ALARM_CONTROL_SUBJECTS)
    assert_no_leaked_msc_subjects(subs)
    pre_paths, all_paths, ckeys = [], [], []
    for sub in subs:
        sdir = root / sub
        ps = sorted(sdir.glob("ses-*_schaefer200.npz"))
        if len(ps) >= 6:
            pre_paths.append(ps[:3])
            all_paths.append(ps[:6])
            ckeys.append(("ds000224", sub))
    return {"pre_paths": pre_paths, "all_paths": all_paths, "ckeys": ckeys}


def _build_ds002766_obs(
    disc: dict[str, Any], C0: np.ndarray, C_tilde: np.ndarray, normative: NormativeReference, cfg: V9AtlasBuildConfig
) -> V9CohortObservation:
    tw = fit_group_eb_cohort_twins(
        disc["pre_paths"], 2.2, C0, C_tilde, normative=normative, c_norm=cfg.c_norm,
        cohort_cache_key="ds002766_cast", cache_dir=cfg.cache_dir, eb_shrinkage_power=cfg.eb_shrinkage_power, spectral_parity=cfg.spectral_parity,
    )
    base_grp: V9Baseline = tw["group_baseline"]
    n_pre_w, n_cast_w, n_post_w = disc["n_pre_w"], disc["n_cast_w"], disc["n_post_w"]
    n_days = n_pre_w + n_cast_w + n_post_w
    n_s = len(disc["win_paths"])
    subj_fc0 = np.empty((n_s, n_days, 200, 200), dtype=np.float64)
    subj_alff = np.empty((n_s, n_days, 200), dtype=np.float64)
    subj_asym = np.empty((n_s, n_days, 200, 200), dtype=np.float64)
    for si, wps in enumerate(disc["win_paths"]):
        fcs, als, asys = [], [], []
        for p in wps:
            d = np.load(p, allow_pickle=True)
            fcs.append(np.asarray(d["fc0"], dtype=np.float64)[:200, :200])
            als.append(np.asarray(d["alff"], dtype=np.float64)[:200])
            akey = "fc_lag22s_asym" if "fc_lag22s_asym" in d else "fc_lag1_asym"
            asys.append(np.asarray(d[akey], dtype=np.float64)[:200, :200])
        al_arr = np.stack(als, axis=0)
        subj_fc0[si] = np.stack(fcs, axis=0)
        subj_alff[si] = al_arr / np.maximum(al_arr[:n_pre_w].mean(axis=0), 1.0e-12)[None, :] * base_grp.theta[None, :]
        subj_asym[si] = np.stack(asys, axis=0)

    b_stim = np.zeros(200, dtype=np.float64)
    b_stim[disc["l_sm1_union"]] = -1.0
    u_cast = _stim_u_ext(base_grp, b_stim, cfg.kappa_0, is_focal_neuromod=False)
    ones = np.ones(200, dtype=np.float64)
    segs, obs_u = [], [ones]
    for t in range(n_days - 1):
        u_next = u_cast if (n_pre_w <= t + 1 < n_pre_w + n_cast_w) else ones
        segs.append(V9SegmentSpec(duration_days=1.0, u_ext_active=u_next, mode="continuous"))
        obs_u.append(u_next)

    coh = V9CohortObservation(
        cohort_id="ds002766_cast",
        baseline=base_grp,
        segments=segs,
        eval_indices=list(range(n_pre_w + 6, n_pre_w + n_cast_w)),
        pre_indices=list(range(0, n_pre_w)),
        fc0_obs=subj_fc0.mean(axis=0),
        alff_obs=subj_alff.mean(axis=0),
        fc_lag_asym_obs=subj_asym.mean(axis=0),
        obs_u_ext=obs_u,
        has_active_obs_drive=True,
        subject_fc0_obs=subj_fc0,
        subject_alff_obs=subj_alff,
        subject_fc_lag_asym_obs=subj_asym,
        subject_eb_twins=tw["subject_eb_twins"],
        subject_rhos=tw["subject_rhos"],
        subject_cluster_keys=disc["ckeys"],
        b_stim_signed=b_stim,
        is_focal_neuromod=False,
        kappa_0=cfg.kappa_0,
        target_nodes=disc["l_sm1_union"],
        tr_sec=2.2,
        n_effective_scans=n_s * 7,
    )
    return _attach_rtm(coh, tw["subject_fc0_pre"], tw["subject_rhos"], normative, cfg.rtm_target)


def _build_ds007022_obs(
    cohort_id: str, disc: dict[str, Any], atlas: VolumetricSchaefer200Atlas,
    C0: np.ndarray, C_tilde: np.ndarray, normative: NormativeReference, cfg: V9AtlasBuildConfig,
) -> V9CohortObservation:
    tw = fit_group_eb_cohort_twins(
        disc["pre_paths"], DS007022_TR_SEC, C0, C_tilde, normative=normative, c_norm=cfg.c_norm,
        cohort_cache_key=cohort_id, cache_dir=cfg.cache_dir, eb_shrinkage_power=cfg.eb_shrinkage_power, spectral_parity=cfg.spectral_parity,
    )
    base_grp: V9Baseline = tw["group_baseline"]
    n_s = len(disc["all_paths"])
    subj_fc0 = np.empty((n_s, 6, 200, 200), dtype=np.float64)
    subj_alff = np.empty((n_s, 6, 200), dtype=np.float64)
    subj_asym = np.empty((n_s, 6, 200, 200), dtype=np.float64)
    for si, sps in enumerate(disc["all_paths"]):
        fcs, als, asys = [], [], []
        for p in sps:
            d = np.load(p, allow_pickle=True)
            fcs.append(np.asarray(d["fc0"], dtype=np.float64)[:200, :200])
            als.append(np.asarray(d["alff"], dtype=np.float64)[:200])
            asys.append(np.asarray(d["fc_lag1_asym"], dtype=np.float64)[:200, :200])
        al_arr = np.stack(als, axis=0)
        subj_fc0[si] = np.stack(fcs, axis=0)
        subj_alff[si] = al_arr / np.maximum(al_arr[0], 1.0e-12)[None, :] * base_grp.theta[None, :]
        subj_asym[si] = np.stack(asys, axis=0)

    b_stim = np.zeros(200, dtype=np.float64)
    b_stim[_bilateral_hand_sommot_nodes(atlas)] = +1.0
    u_tr = _stim_u_ext(base_grp, b_stim, cfg.kappa_0, is_focal_neuromod=False)
    ones = np.ones(200, dtype=np.float64)
    segs = [
        V9SegmentSpec(duration_days=7.0, u_ext_active=u_tr, mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0),
        V9SegmentSpec(duration_days=35.0, u_ext_active=u_tr, mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0),
        V9SegmentSpec(duration_days=49.0, u_ext_active=u_tr, mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0),
        V9SegmentSpec(duration_days=91.0, u_ext_active=u_tr, mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0),
        V9SegmentSpec(duration_days=75.0, u_ext_active=ones, mode="continuous"),
    ]
    coh = V9CohortObservation(
        cohort_id=cohort_id,
        baseline=base_grp,
        segments=segs,
        eval_indices=[2, 3, 4],
        pre_indices=[0],
        fc0_obs=subj_fc0.mean(axis=0),
        alff_obs=subj_alff.mean(axis=0),
        fc_lag_asym_obs=subj_asym.mean(axis=0),
        obs_u_ext=[ones] * 6,
        has_active_obs_drive=False,
        subject_fc0_obs=subj_fc0,
        subject_alff_obs=subj_alff,
        subject_fc_lag_asym_obs=subj_asym,
        subject_eb_twins=tw["subject_eb_twins"],
        subject_rhos=tw["subject_rhos"],
        subject_cluster_keys=disc["ckeys"],
        b_stim_signed=b_stim,
        is_focal_neuromod=False,
        kappa_0=cfg.kappa_0,
        target_nodes=list(SCHAEFER200_BILATERAL_SOMMOT),
        tr_sec=DS007022_TR_SEC,
        n_effective_scans=n_s * 3,
    )
    return _attach_rtm(coh, tw["subject_fc0_pre"], tw["subject_rhos"], normative, cfg.rtm_target)


def _build_scidata2025_obs(
    cohort_id: str, disc: dict[str, Any], is_focal: bool,
    C0: np.ndarray, C_tilde: np.ndarray, normative: NormativeReference, cfg: V9AtlasBuildConfig,
) -> V9CohortObservation:
    tw = fit_group_eb_cohort_twins(
        disc["pre_paths"], 2.0, C0, C_tilde, normative=normative, c_norm=cfg.c_norm,
        cohort_cache_key=cohort_id, cache_dir=cfg.cache_dir, eb_shrinkage_power=cfg.eb_shrinkage_power, spectral_parity=cfg.spectral_parity,
    )
    base_grp: V9Baseline = tw["group_baseline"]
    n_s = len(disc["recs"])
    subj_fc0 = np.zeros((n_s, 2, 200, 200), dtype=np.float64)
    subj_alff = np.ones((n_s, 2, 200), dtype=np.float64) * base_grp.theta[None, None, :]
    subj_asym = np.zeros((n_s, 2, 200, 200), dtype=np.float64)
    counts = np.zeros(200, dtype=np.float64)
    for si, (rec, p0_l, p1) in enumerate(zip(disc["recs"], disc["pre_paths"], disc["post_paths"])):
        d0, d1 = np.load(p0_l[0], allow_pickle=True), np.load(p1, allow_pickle=True)
        al0 = np.maximum(np.asarray(d0["alff"], dtype=np.float64)[:200], 1.0e-12)
        subj_fc0[si, 0] = np.asarray(d0["fc0"], dtype=np.float64)[:200, :200]
        subj_fc0[si, 1] = np.asarray(d1["fc0"], dtype=np.float64)[:200, :200]
        subj_alff[si, 0] = base_grp.theta
        subj_alff[si, 1] = np.asarray(d1["alff"], dtype=np.float64)[:200] / al0 * base_grp.theta
        subj_asym[si, 0] = np.asarray(d0["fc_lag1_asym"], dtype=np.float64)[:200, :200]
        subj_asym[si, 1] = np.asarray(d1["fc_lag1_asym"], dtype=np.float64)[:200, :200]
        ti = rec.get("target_parcel_idx", [])
        if isinstance(ti, int):
            ti = [ti]
        for pid in ti:
            if 0 <= int(pid) < 200:
                counts[int(pid)] += 1.0
        for pid in rec.get("coil_spread_parcel_idx", []):
            if 0 <= int(pid) < 200 and int(pid) not in ti:
                counts[int(pid)] += 0.5
    if float(counts.max()) > 0:
        b_stim = counts / float(counts.max())
    else:
        b_stim = np.zeros(200, dtype=np.float64)
        b_stim[[23, 25]] = 1.0
    u_act = _stim_u_ext(base_grp, b_stim, cfg.kappa_0, is_focal_neuromod=is_focal, resolvent_damping=cfg.focal_resolvent_damping)
    ones = np.ones(200, dtype=np.float64)
    segs = [V9SegmentSpec(duration_days=7.0, u_ext_active=u_act, mode="pulsed", pulse_days=0.75 / 24.0, cycle_days=1.0)]
    coh = V9CohortObservation(
        cohort_id=cohort_id, baseline=base_grp, segments=segs,
        eval_indices=[1], pre_indices=[0],
        fc0_obs=subj_fc0.mean(axis=0), alff_obs=subj_alff.mean(axis=0), fc_lag_asym_obs=subj_asym.mean(axis=0),
        obs_u_ext=[ones, ones], has_active_obs_drive=False,
        subject_fc0_obs=subj_fc0, subject_alff_obs=subj_alff, subject_fc_lag_asym_obs=subj_asym,
        subject_eb_twins=tw["subject_eb_twins"], subject_rhos=tw["subject_rhos"],
        subject_cluster_keys=disc["ckeys"], b_stim_signed=b_stim,
        is_focal_neuromod=is_focal, kappa_0=cfg.kappa_0,
        target_nodes=np.flatnonzero(b_stim > 1.0e-6).tolist(), tr_sec=2.0, n_effective_scans=n_s,
    )
    return _attach_rtm(coh, tw["subject_fc0_pre"], tw["subject_rhos"], normative, cfg.rtm_target)


def _build_ds006693_obs(
    cohort_id: str, arm: str, disc: dict[str, Any], atlas: VolumetricSchaefer200Atlas,
    C0: np.ndarray, C_tilde: np.ndarray, normative: NormativeReference, cfg: V9AtlasBuildConfig,
) -> V9CohortObservation:
    tw = fit_group_eb_cohort_twins(
        disc["pre_paths"], DS006693_TR_SEC, C0, C_tilde, normative=normative, c_norm=cfg.c_norm,
        cohort_cache_key=cohort_id, cache_dir=cfg.cache_dir, eb_shrinkage_power=cfg.eb_shrinkage_power, spectral_parity=cfg.spectral_parity,
    )
    base_grp: V9Baseline = tw["group_baseline"]
    n_s = len(disc["pre_paths"])
    subj_fc0 = np.empty((n_s, 3, 200, 200), dtype=np.float64)
    subj_alff = np.empty((n_s, 3, 200), dtype=np.float64)
    subj_asym = np.empty((n_s, 3, 200, 200), dtype=np.float64)
    for si, (p0_l, posts) in enumerate(zip(disc["pre_paths"], disc["post_lists"])):
        d0 = np.load(p0_l[0], allow_pickle=True)
        al0 = np.maximum(np.asarray(d0["alff"], dtype=np.float64)[:200], 1.0e-12)
        f0 = np.asarray(d0["fc0"], dtype=np.float64)[:200, :200]
        a0 = np.asarray(d0["fc_lag1_asym"], dtype=np.float64)[:200, :200]
        pf, pa, pas = [], [], []
        for pp in posts:
            dp = np.load(pp, allow_pickle=True)
            pf.append(np.asarray(dp["fc0"], dtype=np.float64)[:200, :200])
            pa.append(np.asarray(dp["alff"], dtype=np.float64)[:200] / al0 * base_grp.theta)
            pas.append(np.asarray(dp["fc_lag1_asym"], dtype=np.float64)[:200, :200])
        for ti in (0, 1):
            subj_fc0[si, ti], subj_alff[si, ti], subj_asym[si, ti] = f0, base_grp.theta, a0
        subj_fc0[si, 2], subj_alff[si, 2], subj_asym[si, 2] = np.mean(pf, axis=0), np.mean(pa, axis=0), np.mean(pas, axis=0)

    ap_map = get_ds006693_arm_parcels(atlas)
    if arm in ("aOFC", "pOFC"):
        tms_nodes = list(ap_map[arm]["tms_spread_parcels"])
        target_nodes = list(ap_map[arm]["circuit_parcels"])
    else:
        tms_nodes = sorted(set(ap_map["aOFC"]["tms_spread_parcels"]) | set(ap_map["pOFC"]["tms_spread_parcels"]))
        target_nodes = sorted(set(ap_map["aOFC"]["circuit_parcels"]) | set(ap_map["pOFC"]["circuit_parcels"]))

    b_stim = np.zeros(200, dtype=np.float64)
    b_stim[tms_nodes] = -1.0
    u_act = _stim_u_ext(base_grp, b_stim, cfg.kappa_0, is_focal_neuromod=True, resolvent_damping=cfg.focal_resolvent_damping)
    ones = np.ones(200, dtype=np.float64)
    segs = [
        V9SegmentSpec(duration_days=20.0 / (24.0 * 60.0), u_ext_active=u_act, mode="continuous"),
        V9SegmentSpec(duration_days=15.0 / (24.0 * 60.0), u_ext_active=ones, mode="continuous"),
    ]
    coh = V9CohortObservation(
        cohort_id=cohort_id, baseline=base_grp, segments=segs,
        eval_indices=[2], pre_indices=[0],
        fc0_obs=subj_fc0.mean(axis=0), alff_obs=subj_alff.mean(axis=0), fc_lag_asym_obs=subj_asym.mean(axis=0),
        obs_u_ext=[ones, ones, ones], has_active_obs_drive=False,
        subject_fc0_obs=subj_fc0, subject_alff_obs=subj_alff, subject_fc_lag_asym_obs=subj_asym,
        subject_eb_twins=tw["subject_eb_twins"], subject_rhos=tw["subject_rhos"],
        subject_cluster_keys=disc["ckeys"], b_stim_signed=b_stim,
        is_focal_neuromod=True, kappa_0=cfg.kappa_0,
        target_nodes=target_nodes, tr_sec=DS006693_TR_SEC,
        n_effective_scans=sum(len(pp) for pp in disc["post_lists"]),
    )
    return _attach_rtm(coh, tw["subject_fc0_pre"], tw["subject_rhos"], normative, cfg.rtm_target)


def _build_ds005598_obs(
    paradigm: str, disc: dict[str, Any], atlas: VolumetricSchaefer200Atlas,
    C0: np.ndarray, C_tilde: np.ndarray, normative: NormativeReference, cfg: V9AtlasBuildConfig,
) -> V9CohortObservation:
    cid = f"ds005598_{paradigm}"
    tw = fit_group_eb_cohort_twins(
        disc["pre_paths"], DS005598_TR_SEC, C0, C_tilde, normative=normative, c_norm=cfg.c_norm,
        cohort_cache_key=cid, cache_dir=cfg.cache_dir, eb_shrinkage_power=cfg.eb_shrinkage_power, spectral_parity=cfg.spectral_parity,
    )
    base_grp: V9Baseline = tw["group_baseline"]
    n_s = len(disc["pre_paths"])
    subj_fc0 = np.empty((n_s, 3, 200, 200), dtype=np.float64)
    subj_alff = np.empty((n_s, 3, 200), dtype=np.float64)
    subj_asym = np.empty((n_s, 3, 200, 200), dtype=np.float64)
    pre_task_ratios = []
    for si, (p0_l, p1, pr) in enumerate(zip(disc["pre_paths"], disc["post_paths"], disc["rest_paths"])):
        d0, d1 = np.load(p0_l[0], allow_pickle=True), np.load(p1, allow_pickle=True)
        al0 = np.maximum(np.asarray(d0["alff"], dtype=np.float64)[:200], 1.0e-12)
        f0 = np.asarray(d0["fc0"], dtype=np.float64)[:200, :200]
        a0 = np.asarray(d0["fc_lag1_asym"], dtype=np.float64)[:200, :200]
        for ti in (0, 1):
            subj_fc0[si, ti], subj_alff[si, ti], subj_asym[si, ti] = f0, base_grp.theta, a0
        subj_fc0[si, 2] = np.asarray(d1["fc0"], dtype=np.float64)[:200, :200]
        subj_alff[si, 2] = np.asarray(d1["alff"], dtype=np.float64)[:200] / al0 * base_grp.theta
        subj_asym[si, 2] = np.asarray(d1["fc_lag1_asym"], dtype=np.float64)[:200, :200]
        if cfg.use_ds005598_task_map:
            dr = np.load(pr, allow_pickle=True)
            alr = np.maximum(np.asarray(dr["alff"], dtype=np.float64)[:200], 1.0e-12)
            pre_task_ratios.append(np.log(al0 / alr))

    net = _schaefer_network_indices(atlas)
    if paradigm == "reward_motor":
        prim = net["LH_SomMot"]
        sec = sorted(set(net["LH_DorsAttn"]) | set(net["Limbic_OFC"]))
    else:
        prim = net["LH_SomMot"]
        sec = sorted(set(net["LH_DorsAttn"]) | set(net["RH_DorsAttn"]) | set(net["LH_Vis"]) | set(net["RH_Vis"]))

    b_stim = np.zeros(200, dtype=np.float64)
    if cfg.use_ds005598_task_map and pre_task_ratios:
        mean_log_act = np.mean(pre_task_ratios, axis=0)
        b_raw = np.maximum(mean_log_act, 0.0)
        if float(np.max(b_raw)) > 1.0e-6:
            b_stim = b_raw / float(np.max(b_raw))
        else:
            for pid in sec:
                b_stim[pid] = 0.5
            for pid in prim:
                b_stim[pid] = 1.0
    else:
        for pid in sec:
            b_stim[pid] = 0.5
        for pid in prim:
            b_stim[pid] = 1.0

    u_act = _stim_u_ext(base_grp, b_stim, cfg.kappa_0, is_focal_neuromod=False)
    ones = np.ones(200, dtype=np.float64)
    segs = [
        V9SegmentSpec(duration_days=1.0 / 24.0, u_ext_active=u_act, mode="continuous"),
        V9SegmentSpec(duration_days=10.0 / (24.0 * 60.0), u_ext_active=ones, mode="continuous"),
    ]
    coh = V9CohortObservation(
        cohort_id=cid, baseline=base_grp, segments=segs,
        eval_indices=[2], pre_indices=[0],
        fc0_obs=subj_fc0.mean(axis=0), alff_obs=subj_alff.mean(axis=0), fc_lag_asym_obs=subj_asym.mean(axis=0),
        obs_u_ext=[ones, ones, ones], has_active_obs_drive=False,
        subject_fc0_obs=subj_fc0, subject_alff_obs=subj_alff, subject_fc_lag_asym_obs=subj_asym,
        subject_eb_twins=tw["subject_eb_twins"], subject_rhos=tw["subject_rhos"],
        subject_cluster_keys=disc["ckeys"], b_stim_signed=b_stim,
        is_focal_neuromod=False, kappa_0=cfg.kappa_0,
        target_nodes=sorted(set(prim) | set(sec)), tr_sec=DS005598_TR_SEC, n_effective_scans=n_s,
    )
    return _attach_rtm(coh, tw["subject_fc0_pre"], tw["subject_rhos"], normative, cfg.rtm_target)


def _build_paired_obs(
    cohort_id: str,
    disc: dict[str, Any],
    tr_sec: float,
    spread_nodes: list[int],
    polarity: float,
    schedule_kind: str,
    duration_days: float,
    pulse_hours: float,
    post_rest_hours: float,
    is_focal_neuromod: bool,
    has_active_obs_drive: bool,
    C0: np.ndarray,
    C_tilde: np.ndarray,
    normative: NormativeReference,
    cfg: V9AtlasBuildConfig,
) -> V9CohortObservation:
    tw = fit_group_eb_cohort_twins(
        disc["pre_paths"], tr_sec, C0, C_tilde, normative=normative, c_norm=cfg.c_norm,
        cohort_cache_key=cohort_id, cache_dir=cfg.cache_dir, eb_shrinkage_power=cfg.eb_shrinkage_power, spectral_parity=cfg.spectral_parity,
    )
    base_grp: V9Baseline = tw["group_baseline"]
    n_s = len(disc["pre_paths"])
    ones = np.ones(200, dtype=np.float64)

    b_stim = np.zeros(200, dtype=np.float64)
    b_stim[spread_nodes] = float(polarity)
    u_act = _stim_u_ext(base_grp, b_stim, cfg.kappa_0, is_focal_neuromod=is_focal_neuromod, resolvent_damping=cfg.focal_resolvent_damping)
    circuit_nodes = (
        list(spread_nodes)
        if not is_focal_neuromod or len(spread_nodes) >= 4
        else _frozen_j0_circuit_nodes(base_grp, spread_nodes, polarity, min_circuit_size=12)
    )

    if schedule_kind == "acute_rest":
        segs = [
            V9SegmentSpec(duration_days=pulse_hours / 24.0, u_ext_active=u_act, mode="continuous"),
            V9SegmentSpec(duration_days=post_rest_hours / 24.0, u_ext_active=ones, mode="continuous"),
        ]
        n_t, eval_idx, obs_u = 3, [2], [ones, ones, ones]
    elif schedule_kind == "daily_pulsed":
        segs = [
            V9SegmentSpec(
                duration_days=float(duration_days), u_ext_active=u_act, mode="pulsed",
                pulse_days=pulse_hours / 24.0, cycle_days=1.0,
            )
        ]
        n_t, eval_idx, obs_u = 2, [1], [ones, ones]
    elif schedule_kind == "continuous_global":
        segs = [V9SegmentSpec(duration_days=float(duration_days), u_ext_active=u_act, mode="continuous")]
        n_t, eval_idx = 2, [1]
        obs_u = [ones, u_act] if has_active_obs_drive else [ones, ones]
    else:
        raise ValueError(schedule_kind)

    subj_fc0 = np.empty((n_s, n_t, 200, 200), dtype=np.float64)
    subj_alff = np.empty((n_s, n_t, 200), dtype=np.float64)
    subj_asym = np.empty((n_s, n_t, 200, 200), dtype=np.float64)
    for si, (p0_l, p1) in enumerate(zip(disc["pre_paths"], disc["post_paths"])):
        d0, d1 = np.load(p0_l[0], allow_pickle=True), np.load(p1, allow_pickle=True)
        al0 = np.maximum(np.asarray(d0["alff"], dtype=np.float64)[:200], 1.0e-12)
        f0 = np.asarray(d0["fc0"], dtype=np.float64)[:200, :200]
        a0 = np.asarray(d0["fc_lag1_asym"], dtype=np.float64)[:200, :200]
        for ti in range(n_t - 1):
            subj_fc0[si, ti], subj_alff[si, ti], subj_asym[si, ti] = f0, base_grp.theta, a0
        subj_fc0[si, -1] = np.asarray(d1["fc0"], dtype=np.float64)[:200, :200]
        subj_alff[si, -1] = np.asarray(d1["alff"], dtype=np.float64)[:200] / al0 * base_grp.theta
        subj_asym[si, -1] = np.asarray(d1["fc_lag1_asym"], dtype=np.float64)[:200, :200]

    coh = V9CohortObservation(
        cohort_id=cohort_id, baseline=base_grp, segments=segs,
        eval_indices=eval_idx, pre_indices=[0],
        fc0_obs=subj_fc0.mean(axis=0), alff_obs=subj_alff.mean(axis=0), fc_lag_asym_obs=subj_asym.mean(axis=0),
        obs_u_ext=obs_u, has_active_obs_drive=has_active_obs_drive,
        subject_fc0_obs=subj_fc0, subject_alff_obs=subj_alff, subject_fc_lag_asym_obs=subj_asym,
        subject_eb_twins=tw["subject_eb_twins"], subject_rhos=tw["subject_rhos"],
        subject_cluster_keys=disc["ckeys"], b_stim_signed=b_stim,
        is_focal_neuromod=is_focal_neuromod, kappa_0=cfg.kappa_0,
        target_nodes=circuit_nodes, tr_sec=tr_sec, n_effective_scans=n_s,
    )
    return _attach_rtm(coh, tw["subject_fc0_pre"], tw["subject_rhos"], normative, cfg.rtm_target)


def _build_ds004021_obs(
    disc: dict[str, Any], nodes: list[int],
    C0: np.ndarray, C_tilde: np.ndarray, normative: NormativeReference, cfg: V9AtlasBuildConfig,
) -> V9CohortObservation:
    tw = fit_group_eb_cohort_twins(
        disc["pre_paths"], 2.0, C0, C_tilde, normative=normative, c_norm=cfg.c_norm,
        cohort_cache_key="ds004021_visuomotor_adapt", cache_dir=cfg.cache_dir, eb_shrinkage_power=cfg.eb_shrinkage_power, spectral_parity=cfg.spectral_parity,
    )
    base_grp: V9Baseline = tw["group_baseline"]
    n_s = len(disc["all_paths"])
    subj_fc0 = np.empty((n_s, 6, 200, 200), dtype=np.float64)
    subj_alff = np.empty((n_s, 6, 200), dtype=np.float64)
    subj_asym = np.empty((n_s, 6, 200, 200), dtype=np.float64)
    for si, paths in enumerate(disc["all_paths"]):
        al0 = None
        for ti, p in enumerate(paths):
            d = np.load(p, allow_pickle=True)
            subj_fc0[si, ti] = np.asarray(d["fc0"], dtype=np.float64)[:200, :200]
            al = np.asarray(d["alff"], dtype=np.float64)[:200]
            if ti == 0:
                al0 = np.maximum(al, 1.0e-12)
                subj_alff[si, ti] = base_grp.theta
            else:
                subj_alff[si, ti] = al / al0 * base_grp.theta
            subj_asym[si, ti] = np.asarray(d["fc_lag1_asym"], dtype=np.float64)[:200, :200]

    b_stim = np.zeros(200, dtype=np.float64)
    b_stim[nodes] = +1.0
    u_adapt = _stim_u_ext(base_grp, b_stim, cfg.kappa_0, is_focal_neuromod=False)
    ones = np.ones(200, dtype=np.float64)
    segs = [
        V9SegmentSpec(duration_days=0.75 / 24.0, u_ext_active=u_adapt, mode="continuous"),
        V9SegmentSpec(duration_days=0.50 / 24.0, u_ext_active=ones, mode="continuous"),
        V9SegmentSpec(duration_days=22.5 / 24.0, u_ext_active=ones, mode="continuous"),
        V9SegmentSpec(duration_days=0.75 / 24.0, u_ext_active=u_adapt, mode="continuous"),
        V9SegmentSpec(duration_days=0.50 / 24.0, u_ext_active=ones, mode="continuous"),
    ]
    coh = V9CohortObservation(
        cohort_id="ds004021_visuomotor_adapt", baseline=base_grp, segments=segs,
        eval_indices=[1, 4], pre_indices=[0],
        fc0_obs=subj_fc0.mean(axis=0), alff_obs=subj_alff.mean(axis=0), fc_lag_asym_obs=subj_asym.mean(axis=0),
        obs_u_ext=[ones] * 6, has_active_obs_drive=False,
        subject_fc0_obs=subj_fc0, subject_alff_obs=subj_alff, subject_fc_lag_asym_obs=subj_asym,
        subject_eb_twins=tw["subject_eb_twins"], subject_rhos=tw["subject_rhos"],
        subject_cluster_keys=disc["ckeys"], b_stim_signed=b_stim,
        is_focal_neuromod=False, kappa_0=cfg.kappa_0,
        target_nodes=nodes, tr_sec=2.0, n_effective_scans=n_s * 2,
    )
    return _attach_rtm(coh, tw["subject_fc0_pre"], tw["subject_rhos"], normative, cfg.rtm_target)


def _build_msc_patch3_obs(
    disc: dict[str, Any], l_sm1_nodes: list[int],
    C0: np.ndarray, C_tilde: np.ndarray, normative: NormativeReference, cfg: V9AtlasBuildConfig,
) -> V9CohortObservation:
    assert_no_leaked_msc_subjects([sub for _, sub in disc["ckeys"]])
    tw = fit_group_eb_cohort_twins(
        disc["pre_paths"], MSC_TR_SEC, C0, C_tilde, normative=normative, c_norm=cfg.c_norm,
        cohort_cache_key="ds000224_MSC_patch3", cache_dir=cfg.cache_dir, eb_shrinkage_power=cfg.eb_shrinkage_power, spectral_parity=cfg.spectral_parity,
    )
    base_grp: V9Baseline = tw["group_baseline"]
    n_s = len(disc["all_paths"])
    subj_fc0 = np.empty((n_s, 6, 200, 200), dtype=np.float64)
    subj_alff = np.empty((n_s, 6, 200), dtype=np.float64)
    subj_asym = np.empty((n_s, 6, 200, 200), dtype=np.float64)
    for si, paths in enumerate(disc["all_paths"]):
        fcs, als, asys = [], [], []
        for p in paths:
            d = np.load(p, allow_pickle=True)
            fcs.append(np.asarray(d["fc0"], dtype=np.float64)[:200, :200])
            als.append(np.asarray(d["alff"], dtype=np.float64)[:200])
            akey = "fc_lag22s_asym" if "fc_lag22s_asym" in d else "fc_lag1_asym"
            asys.append(np.asarray(d[akey], dtype=np.float64)[:200, :200])
        al_arr = np.stack(als, axis=0)
        subj_fc0[si] = np.stack(fcs, axis=0)
        subj_alff[si] = al_arr / np.maximum(al_arr[:3].mean(axis=0), 1.0e-12)[None, :] * base_grp.theta[None, :]
        subj_asym[si] = np.stack(asys, axis=0)

    b_stim = np.zeros(200, dtype=np.float64)
    b_stim[l_sm1_nodes] = -1.0
    u_sham = _stim_u_ext(base_grp, b_stim, cfg.kappa_0, is_focal_neuromod=False)
    ones = np.ones(200, dtype=np.float64)
    segs = [
        V9SegmentSpec(duration_days=1.0, u_ext_active=ones, mode="continuous"),
        V9SegmentSpec(duration_days=1.0, u_ext_active=ones, mode="continuous"),
        V9SegmentSpec(duration_days=5.0, u_ext_active=u_sham, mode="continuous"),
        V9SegmentSpec(duration_days=5.0, u_ext_active=u_sham, mode="continuous"),
        V9SegmentSpec(duration_days=4.0, u_ext_active=u_sham, mode="continuous"),
    ]
    coh = V9CohortObservation(
        cohort_id="ds000224_MSC_patch3", baseline=base_grp, segments=segs,
        eval_indices=[3, 4, 5], pre_indices=[0, 1, 2],
        fc0_obs=subj_fc0.mean(axis=0), alff_obs=subj_alff.mean(axis=0), fc_lag_asym_obs=subj_asym.mean(axis=0),
        obs_u_ext=[ones] * 6, has_active_obs_drive=False,
        subject_fc0_obs=subj_fc0, subject_alff_obs=subj_alff, subject_fc_lag_asym_obs=subj_asym,
        subject_eb_twins=tw["subject_eb_twins"], subject_rhos=tw["subject_rhos"],
        subject_cluster_keys=disc["ckeys"], b_stim_signed=b_stim,
        is_focal_neuromod=False, kappa_0=cfg.kappa_0,
        target_nodes=l_sm1_nodes, tr_sec=MSC_TR_SEC, n_effective_scans=n_s * 3,
    )
    return _attach_rtm(coh, tw["subject_fc0_pre"], tw["subject_rhos"], normative, cfg.rtm_target)


def build_v9_internal_atlas(
    cfg: V9AtlasBuildConfig | None = None,
    atlas: VolumetricSchaefer200Atlas | None = None,
) -> dict[str, Any]:
    cfg = cfg or V9AtlasBuildConfig()
    atlas = atlas or VolumetricSchaefer200Atlas()
    C0 = np.asarray(fetch_mica_mics_group_c0(200)["C0_cortical"], dtype=np.float64)
    C_tilde = build_structural_gate_matrix(C0, 200, floor_eps=cfg.structural_floor_eps, add_homotopic=True)

    v7_tgt = get_v7_external_target_parcels(atlas)
    _, _, _, sp3037 = _spread_from_mni(atlas, DS003037_DLPFC_MNI, DS003037_TARGET_RADIUS_MM)
    sp1408 = sorted(
        set(_spread_from_mni(atlas, DS001408_T4P4_MNI[0], DS001408_TARGET_RADIUS_MM)[3])
        | set(_spread_from_mni(atlas, DS001408_T4P4_MNI[1], DS001408_TARGET_RADIUS_MM)[3])
    )
    sp4021 = sorted(
        set().union(*[_spread_from_mni(atlas, mni, rad)[3] for mni, rad in DS004021_VISUOMOTOR_SEEDS_MNI.values()])
    )

    d_cast = _discover_ds002766()
    d_7022_tr = _discover_ds007022(("Braille", "Music"))
    d_7022_ct = _discover_ds007022(("Control",))
    d_sci_tr = _discover_scidata2025(("function_specific_10Hz_rTMS", "hand_hotspot_10Hz_rTMS"))
    d_sci_ct = _discover_scidata2025(("motor_training_control",))
    d_6693_a = _discover_ds006693("aOFC", "active_ctbs")
    d_6693_p = _discover_ds006693("pOFC", "active_ctbs")
    d_6693_sh = _discover_ds006693("all", "sham_ctbs")
    d_6693_ash = _discover_ds006693("aOFC", "sham_ctbs")
    d_6693_psh = _discover_ds006693("pOFC", "sham_ctbs")
    d_5598_rm = _discover_ds005598("reward_motor")
    d_5598_vr = _discover_ds005598("visuomotor_rot")
    d_8064 = _discover_paired(
        "ds008064", Path("data/v7_parcellated/ds008064"), Path("data/v7_parcellated/ds008064/manifest_ds008064.json"),
        "ses-1_rest", "ses-2_rest",
    )
    d_1927 = {
        site: _discover_paired(
            "ds001927", Path("data/v7_parcellated/ds001927"), Path("data/v7_parcellated/ds001927/manifest_ds001927.json"),
            f"ses-{site}_restpre", f"ses-{site}_restpost",
        )
        for site in ("fro", "occ", "ctr")
    }
    d_3037_act = _discover_paired(
        "ds003037", Path("data/v8_parcellated/ds003037"), Path("data/v8_parcellated/ds003037/ingest_qc_manifest.json"),
        "ses-t0_rest", "ses-t1_rest", arm_filter="active_rtms",
    )
    d_3037_shm = _discover_paired(
        "ds003037", Path("data/v8_parcellated/ds003037"), Path("data/v8_parcellated/ds003037/ingest_qc_manifest.json"),
        "ses-t0_rest", "ses-t1_rest", arm_filter="sham_rtms",
    )
    d_1408_act = _discover_paired(
        "ds001408", Path("data/v8_parcellated/ds001408"), Path("data/v8_parcellated/ds001408/ingest_qc_manifest.json"),
        "ses-1preEEG_rest", "ses-2postEEG_rest", arm_filter="active_nf",
    )
    d_1408_shm = _discover_paired(
        "ds001408", Path("data/v8_parcellated/ds001408"), Path("data/v8_parcellated/ds001408/ingest_qc_manifest.json"),
        "ses-1preEEG_rest", "ses-2postEEG_rest", arm_filter="sham_nf",
    )
    d_4021 = _discover_ds004021()
    d_msc = _discover_msc_patch3()
    d_201 = _discover_paired(
        "ds000201", Path("data/v7_parcellated/ds000201"), Path("data/v7_parcellated/ds000201/manifest_ds000201.json"),
        "full_sleep_rest", "sleep_deprived_rest",
    )

    healthy_fc0_by_sub: dict[tuple[str, str], np.ndarray] = {}
    healthy_sources = [
        ("ds000224_MSC_patch3", d_msc["pre_paths"], d_msc["ckeys"], MSC_TR_SEC),
        ("ds002766_cast", d_cast["pre_paths"], d_cast["ckeys"], 2.2),
        ("ds007022_training", d_7022_tr["pre_paths"], d_7022_tr["ckeys"], DS007022_TR_SEC),
        ("ds007022_control", d_7022_ct["pre_paths"], d_7022_ct["ckeys"], DS007022_TR_SEC),
        ("scidata2025_rtms", d_sci_tr["pre_paths"], d_sci_tr["ckeys"], 2.0),
        ("scidata2025_motor_control", d_sci_ct["pre_paths"], d_sci_ct["ckeys"], 2.0),
        ("ds006693_aOFC_cTBS", d_6693_a["pre_paths"], d_6693_a["ckeys"], DS006693_TR_SEC),
        ("ds006693_pOFC_cTBS", d_6693_p["pre_paths"], d_6693_p["ckeys"], DS006693_TR_SEC),
        ("ds005598_rest_only", [[p] for p in d_5598_rm["rest_paths"]], d_5598_rm["ckeys"], DS005598_TR_SEC),
        ("ds001927_fro_1Hz_rTMS", d_1927["fro"]["pre_paths"], d_1927["fro"]["ckeys"], DS001927_TR_SEC),
        ("ds001408_active_nf", d_1408_act["pre_paths"], d_1408_act["ckeys"], 2.0),
        ("ds001408_sham_nf", d_1408_shm["pre_paths"], d_1408_shm["ckeys"], 2.0),
        ("ds004021_visuomotor_adapt", d_4021["pre_paths"], d_4021["ckeys"], 2.0),
    ]
    for ckey, p_paths, sub_keys, tr_s in healthy_sources:
        raw = compute_or_load_raw_prescan_stats(ckey, p_paths, tr_s, C0, cache_dir=cfg.cache_dir)
        for si, sk in enumerate(sub_keys):
            if sk not in healthy_fc0_by_sub:
                healthy_fc0_by_sub[sk] = raw["fc0_hat"][si]

    normative = build_healthy_normative_reference(list(healthy_fc0_by_sub.values()))

    def _extract_control_pairs(
        cache_key: str, pre_paths: list[list[Path]], post_fc_list: list[np.ndarray], tr_s: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raw = compute_or_load_raw_prescan_stats(cache_key, pre_paths, tr_s, C0, cache_dir=cfg.cache_dir)
        return raw["fc0_hat"], np.stack(post_fc_list, axis=0), raw["rhos"]

    ctrl_specs: list[tuple[str, list[list[Path]], list[np.ndarray], float]] = [
        (
            "ds007022_control",
            d_7022_ct["pre_paths"],
            [np.mean([np.asarray(np.load(sps[t], allow_pickle=True)["fc0"], dtype=np.float64)[:200, :200] for t in (2, 3, 4)], axis=0) for sps in d_7022_ct["all_paths"]],
            DS007022_TR_SEC,
        ),
        (
            "scidata2025_motor_control",
            d_sci_ct["pre_paths"],
            [np.asarray(np.load(p1, allow_pickle=True)["fc0"], dtype=np.float64)[:200, :200] for p1 in d_sci_ct["post_paths"]],
            2.0,
        ),
        (
            "ds006693_sham_cTBS",
            d_6693_sh["pre_paths"],
            [np.mean([np.asarray(np.load(pp, allow_pickle=True)["fc0"], dtype=np.float64)[:200, :200] for pp in posts], axis=0) for posts in d_6693_sh["post_lists"]],
            DS006693_TR_SEC,
        ),
        (
            "ds000224_MSC_patch3",
            d_msc["pre_paths"],
            [np.mean([np.asarray(np.load(sps[t], allow_pickle=True)["fc0"], dtype=np.float64)[:200, :200] for t in (3, 4, 5)], axis=0) for sps in d_msc["all_paths"]],
            MSC_TR_SEC,
        ),
        (
            "ds003037_sham_rtms",
            d_3037_shm["pre_paths"],
            [np.asarray(np.load(p1, allow_pickle=True)["fc0"], dtype=np.float64)[:200, :200] for p1 in d_3037_shm["post_paths"]],
            2.0,
        ),
        (
            "ds001408_sham_nf",
            d_1408_shm["pre_paths"],
            [np.asarray(np.load(p1, allow_pickle=True)["fc0"], dtype=np.float64)[:200, :200] for p1 in d_1408_shm["post_paths"]],
            2.0,
        ),
    ]

    recs_loo, recs_norm = [], []
    per_ctrl_rtm: dict[str, Any] = {}
    for ck, pre_ps, post_fcs, tr_s in ctrl_specs:
        fc_pre, fc_post, rhos = _extract_control_pairs(ck, pre_ps, post_fcs, tr_s)
        refs_l = compute_cohort_rtm_reference_per_subject(fc_pre, normative.fc0_norm_mean, "loo_cohort")
        refs_n = compute_cohort_rtm_reference_per_subject(fc_pre, normative.fc0_norm_mean, "normative")
        c_loo = [(fc_pre[s], fc_post[s], float(rhos[s]), refs_l[s]) for s in range(len(rhos))]
        c_nrm = [(fc_pre[s], fc_post[s], float(rhos[s]), refs_n[s]) for s in range(len(rhos))]
        recs_loo.extend(c_loo)
        recs_norm.extend(c_nrm)
        per_ctrl_rtm[ck] = {
            "n_subjects": len(rhos),
            "mean_rho": round(float(np.mean(rhos)), 4),
            "loo_cohort": calibrate_rtm_gamma_on_controls(c_loo),
            "normative": calibrate_rtm_gamma_on_controls(c_nrm),
        }

    cal_loo = calibrate_rtm_gamma_on_controls(recs_loo)
    cal_norm = calibrate_rtm_gamma_on_controls(recs_norm)
    if cfg.rtm_target == "loo_cohort":
        normative.gamma_rtm = float(cal_loo["gamma_rtm"])
    elif cfg.rtm_target == "normative":
        normative.gamma_rtm = float(cal_norm["gamma_rtm"])
    else:
        normative.gamma_rtm = 0.0

    c_cast = _build_ds002766_obs(d_cast, C0, C_tilde, normative, cfg)
    c_7022_tr = _build_ds007022_obs("ds007022_training", d_7022_tr, atlas, C0, C_tilde, normative, cfg)
    c_sci_tr = _build_scidata2025_obs("scidata2025_rtms", d_sci_tr, True, C0, C_tilde, normative, cfg)
    c_6693_a = _build_ds006693_obs("ds006693_aOFC_cTBS", "aOFC", d_6693_a, atlas, C0, C_tilde, normative, cfg)
    c_6693_p = _build_ds006693_obs("ds006693_pOFC_cTBS", "pOFC", d_6693_p, atlas, C0, C_tilde, normative, cfg)
    c_5598_rm = _build_ds005598_obs("reward_motor", d_5598_rm, atlas, C0, C_tilde, normative, cfg)
    c_5598_vr = _build_ds005598_obs("visuomotor_rot", d_5598_vr, atlas, C0, C_tilde, normative, cfg)
    c_8064 = _build_paired_obs(
        "ds008064_trd_rtms", d_8064, DS008064_TR_SEC, list(v7_tgt["ds008064"]["spread_parcels"]),
        polarity=+1.0, schedule_kind="daily_pulsed", duration_days=42.0, pulse_hours=0.5, post_rest_hours=0.0,
        is_focal_neuromod=True, has_active_obs_drive=False, C0=C0, C_tilde=C_tilde, normative=normative, cfg=cfg,
    )
    c_1927_list = [
        _build_paired_obs(
            f"ds001927_{site}_1Hz_rTMS", d_1927[site], DS001927_TR_SEC,
            list(v7_tgt["ds001927"][site]["spread_parcels"]),
            polarity=-1.0, schedule_kind="acute_rest", duration_days=20.0 / (24.0 * 60.0),
            pulse_hours=20.0 / 60.0, post_rest_hours=10.0 / 60.0,
            is_focal_neuromod=True, has_active_obs_drive=False, C0=C0, C_tilde=C_tilde, normative=normative, cfg=cfg,
        )
        for site in ("fro", "occ", "ctr")
    ]
    c_3037_act = _build_paired_obs(
        "ds003037_active_rtms", d_3037_act, 2.0, sp3037,
        polarity=+1.0, schedule_kind="daily_pulsed", duration_days=14.0, pulse_hours=0.5, post_rest_hours=0.0,
        is_focal_neuromod=True, has_active_obs_drive=False, C0=C0, C_tilde=C_tilde, normative=normative, cfg=cfg,
    )
    c_1408_act = _build_paired_obs(
        "ds001408_active_nf", d_1408_act, 2.0, sp1408,
        polarity=+1.0, schedule_kind="acute_rest", duration_days=0.5 / 24.0, pulse_hours=0.5, post_rest_hours=10.0 / 60.0,
        is_focal_neuromod=True, has_active_obs_drive=False, C0=C0, C_tilde=C_tilde, normative=normative, cfg=cfg,
    )
    c_4021 = _build_ds004021_obs(d_4021, sp4021, C0, C_tilde, normative, cfg)

    active_arms = [
        c_cast, c_7022_tr, c_sci_tr, c_6693_a, c_6693_p, c_5598_rm, c_5598_vr,
        c_8064, *c_1927_list, c_3037_act, c_1408_act, c_4021,
    ]

    c_7022_ct = _build_ds007022_obs("ds007022_control", d_7022_ct, atlas, C0, C_tilde, normative, cfg)
    c_sci_ct = _build_scidata2025_obs("scidata2025_motor_control", d_sci_ct, False, C0, C_tilde, normative, cfg)
    c_6693_sh = _build_ds006693_obs("ds006693_sham_cTBS", "all", d_6693_sh, atlas, C0, C_tilde, normative, cfg)
    c_6693_ash = _build_ds006693_obs("ds006693_aOFC_sham", "aOFC", d_6693_ash, atlas, C0, C_tilde, normative, cfg)
    c_6693_psh = _build_ds006693_obs("ds006693_pOFC_sham", "pOFC", d_6693_psh, atlas, C0, C_tilde, normative, cfg)
    c_msc = _build_msc_patch3_obs(d_msc, d_cast["l_sm1_union"], C0, C_tilde, normative, cfg)
    c_3037_shm = _build_paired_obs(
        "ds003037_sham_rtms", d_3037_shm, 2.0, sp3037,
        polarity=+1.0, schedule_kind="daily_pulsed", duration_days=14.0, pulse_hours=0.5, post_rest_hours=0.0,
        is_focal_neuromod=True, has_active_obs_drive=False, C0=C0, C_tilde=C_tilde, normative=normative, cfg=cfg,
    )
    c_1408_shm = _build_paired_obs(
        "ds001408_sham_nf", d_1408_shm, 2.0, sp1408,
        polarity=+1.0, schedule_kind="acute_rest", duration_days=0.5 / 24.0, pulse_hours=0.5, post_rest_hours=10.0 / 60.0,
        is_focal_neuromod=True, has_active_obs_drive=False, C0=C0, C_tilde=C_tilde, normative=normative, cfg=cfg,
    )
    control_arms = [c_7022_ct, c_sci_ct, c_6693_sh, c_msc, c_3037_shm, c_1408_shm]

    rct_pairs = [
        ("ds006693_aOFC_RCT", c_6693_a, c_6693_ash),
        ("ds006693_pOFC_RCT", c_6693_p, c_6693_psh),
        ("ds003037_CUD_rTMS_RCT", c_3037_act, c_3037_shm),
        ("ds001408_EEG_NF_RCT", c_1408_act, c_1408_shm),
    ]

    c_sleep = _build_paired_obs(
        "ds000201_sleep_3h", d_201, DS000201_TR_SEC, list(range(200)),
        polarity=-1.0, schedule_kind="continuous_global", duration_days=3.0 / 24.0,
        pulse_hours=0.0, post_rest_hours=0.0,
        is_focal_neuromod=False, has_active_obs_drive=True, C0=C0, C_tilde=C_tilde, normative=normative, cfg=cfg,
    )

    return {
        "active_arms": active_arms,
        "control_arms": control_arms,
        "rct_pairs": rct_pairs,
        "sleep_boundary": c_sleep,
        "normative": normative,
        "rtm_calibration": {
            "active_rtm_target": cfg.rtm_target,
            "gamma_rtm_used": normative.gamma_rtm,
            "pooled_loo_cohort": cal_loo,
            "pooled_normative": cal_norm,
            "per_control_arm": per_ctrl_rtm,
        },
        "C0": C0,
        "C_tilde": C_tilde,
    }
