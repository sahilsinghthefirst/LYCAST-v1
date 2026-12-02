from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from brain_rewire.data.adapters import MOUBaseline, load_frozen_mou_baseline
from brain_rewire.data.atlas import (
    CAST_MAIN_TR_SEC,
    CAST_SUBJECTS,
    DS000201_TR_SEC,
    DS001927_TR_SEC,
    DS005598_TR_SEC,
    DS006693_TR_SEC,
    DS007022_TR_SEC,
    DS008064_TR_SEC,
    SCHAEFER200_BILATERAL_SOMMOT,
    VolumetricSchaefer200Atlas,
    get_ds006693_arm_parcels,
    get_v7_external_target_parcels,
)
from brain_rewire.stc.inversion import V8CohortObservation
from brain_rewire.stc.operator import (
    V8SegmentSpec,
    compute_linear_response_u_ext,
    drive_to_u_ext,
)

PREREG_DRIVES: dict[str, float] = {
    "ds002766_cast": -0.65,
    "ds007022_training": +0.30,
    "scidata2025_rtms": +0.45,
    "ds006693_aOFC_cTBS": -0.55,
    "ds006693_pOFC_cTBS": -0.55,
    "ds005598_reward_motor": +0.40,
    "ds005598_visuomotor_rot": +0.40,
}


def _stim_u_ext(
    baseline: MOUBaseline,
    b_stim_signed: np.ndarray,
    kappa_stim: float,
    is_focal_neuromod: bool,
    stim_mode: str = "linresp",
) -> np.ndarray:
    b = np.asarray(b_stim_signed, dtype=np.float64)
    if is_focal_neuromod and stim_mode == "linresp":
        u, _ = compute_linear_response_u_ext(baseline, b, kappa_stim=abs(float(kappa_stim)))
        return u
    max_b = float(np.max(np.abs(b)))
    drv = (b / max(max_b, 1.0e-12)) * abs(float(kappa_stim)) if max_b > 1.0e-12 else np.zeros_like(b)
    return drive_to_u_ext(drv)


def _frozen_j0_circuit_nodes(
    baseline: MOUBaseline,
    spread_nodes: list[int],
    polarity: float,
    min_circuit_size: int = 12,
) -> list[int]:
    sp = sorted(set(int(x) for x in spread_nodes))
    if len(sp) >= 4:
        return sp
    b = np.zeros(baseline.n_rois, dtype=np.float64)
    b[sp] = float(polarity) if abs(polarity) > 0 else 1.0
    _, dx = compute_linear_response_u_ext(baseline, b, kappa_stim=0.5)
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


def _group_baseline_from_adapters(adapter_paths: list[Path], tr_sec: float) -> MOUBaseline:
    bases = [load_frozen_mou_baseline(p) for p in adapter_paths]
    return MOUBaseline.from_generator(
        np.mean([b.J0 for b in bases], axis=0),
        np.mean([b.Sigma_in0 for b in bases], axis=0),
        tr_sec=tr_sec,
    )


def load_ds002766_subject_timeline(
    subject: str,
    cast_cache_root: str | Path = "data/parcellated/ds002766",
    adapter_dir: str | Path = "results/v4/e2/adapters/ds002766",
) -> dict[str, Any]:
    sdir = Path(cast_cache_root) / subject
    loc = json.loads((sdir / "precast_motor_localizer.json").read_text(encoding="utf-8"))
    l_sm1 = list(loc["schaefer200"]["left_sm1_hand_idx"])
    r_sm1 = list(loc["schaefer200"]["right_sm1_hand_idx"])
    pi, pj = tuple(loc["schaefer200"]["primary_edge"])
    tr_sec = CAST_MAIN_TR_SEC[subject]

    base = load_frozen_mou_baseline(Path(adapter_dir) / f"{subject}_mou_baseline_schaefer200.npz")
    paths = sorted(sdir.glob("ses-*_schaefer200.npz"))

    fc0_list, alff_list, asym_list, conds, sessions = [], [], [], [], []
    for p in paths:
        d = np.load(p, allow_pickle=True)
        fc0_list.append(np.asarray(d["fc0"], dtype=np.float64)[:200, :200])
        alff_list.append(np.asarray(d["alff"], dtype=np.float64)[:200])
        asym_list.append(np.asarray(d["fc_lag1_asym"], dtype=np.float64)[:200, :200])
        conds.append(str(d["condition"]))
        sessions.append(str(d["session"]))

    fc0_arr = np.stack(fc0_list, axis=0)
    alff_arr = np.stack(alff_list, axis=0)
    asym_arr = np.stack(asym_list, axis=0)
    n_days = len(conds)
    pre_idx = [i for i, c in enumerate(conds) if c == "pre"]
    cast_idx = [i for i, c in enumerate(conds) if c == "cast"]
    post_idx = [i for i, c in enumerate(conds) if c == "post"]

    alff_pre_mean = np.maximum(alff_arr[pre_idx].mean(axis=0), 1.0e-12)
    alff_scaled = alff_arr / alff_pre_mean[None, :] * base.theta[None, :]

    drv = np.zeros((n_days, 200), dtype=np.float64)
    for t in cast_idx:
        drv[t, l_sm1] = PREREG_DRIVES["ds002766_cast"]

    return {
        "subject": subject,
        "tr_sec": tr_sec,
        "baseline": base,
        "left_sm1_idx": l_sm1,
        "right_sm1_idx": r_sm1,
        "primary_edge": (pi, pj),
        "conditions": conds,
        "sessions": sessions,
        "pre_idx": pre_idx,
        "cast_idx": cast_idx,
        "post_idx": post_idx,
        "drive_schedule": drv,
        "dt_steps": np.ones(n_days, dtype=np.float64),
        "fc0_obs": fc0_arr,
        "alff_obs": alff_scaled,
        "fc_lag_asym_obs": asym_arr,
    }


def build_v8_ds002766_cohort(
    cast_cache_root: str | Path = "data/parcellated/ds002766",
    adapter_dir: str | Path = "results/v4/e2/adapters/ds002766",
) -> V8CohortObservation:
    n_pre_w, n_cast_w, n_post_w = 6, 13, 10
    n_days = n_pre_w + n_cast_w + n_post_w
    base_grp = _group_baseline_from_adapters(
        [Path(adapter_dir) / f"{sub}_mou_baseline_schaefer200.npz" for sub in CAST_SUBJECTS],
        tr_sec=2.2,
    )

    subj_fc0 = np.empty((len(CAST_SUBJECTS), n_days, 200, 200), dtype=np.float64)
    subj_alff = np.empty((len(CAST_SUBJECTS), n_days, 200), dtype=np.float64)
    subj_asym = np.empty((len(CAST_SUBJECTS), n_days, 200, 200), dtype=np.float64)
    l_sm1_union: set[int] = set()

    for s_idx, sub in enumerate(CAST_SUBJECTS):
        sdir = Path(cast_cache_root) / sub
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
        win_paths = pre_p[-n_pre_w:] + cast_p[:n_cast_w] + post_p[:n_post_w]
        fc0_s, alff_s, asym_s = [], [], []
        for p in win_paths:
            d = np.load(p, allow_pickle=True)
            fc0_s.append(np.asarray(d["fc0"], dtype=np.float64)[:200, :200])
            alff_s.append(np.asarray(d["alff"], dtype=np.float64)[:200])
            asym_key = "fc_lag22s_asym" if "fc_lag22s_asym" in d else "fc_lag1_asym"
            asym_s.append(np.asarray(d[asym_key], dtype=np.float64)[:200, :200])
        fc0_arr = np.stack(fc0_s, axis=0)
        alff_arr = np.stack(alff_s, axis=0)
        alff_pre = np.maximum(alff_arr[:n_pre_w].mean(axis=0), 1.0e-12)
        subj_fc0[s_idx] = fc0_arr
        subj_alff[s_idx] = alff_arr / alff_pre[None, :] * base_grp.theta[None, :]
        subj_asym[s_idx] = np.stack(asym_s, axis=0)

    drv = np.zeros((n_days, 200), dtype=np.float64)
    drv[n_pre_w : n_pre_w + n_cast_w, sorted(l_sm1_union)] = PREREG_DRIVES["ds002766_cast"]
    ones = np.ones(200, dtype=np.float64)
    segs: list[V8SegmentSpec] = []
    obs_u: list[np.ndarray] = [ones]
    for t in range(n_days - 1):
        u_next = drive_to_u_ext(drv[t + 1])
        segs.append(V8SegmentSpec(duration_days=1.0, u_ext_active=u_next, mode="continuous"))
        obs_u.append(u_next)

    return V8CohortObservation(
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
        target_nodes=sorted(l_sm1_union),
        tr_sec=2.2,
        n_effective_scans=len(CAST_SUBJECTS) * 7,
        baseline_difference=True,
    )


def build_v8_ds007022_cohort(
    arms: tuple[str, ...] = ("Braille", "Music"),
    cohort_id: str = "ds007022_training",
    atlas: VolumetricSchaefer200Atlas | None = None,
    cache_root: str | Path = "data/parcellated/ds007022",
    adapter_dir: str | Path = "results/v4/e2/adapters/ds007022",
) -> V8CohortObservation:
    atlas = atlas or VolumetricSchaefer200Atlas()
    sessions_ordered = ("ses-0", "ses-1", "ses-2", "ses-3", "ses-4", "ses-5")
    root, ad_root = Path(cache_root), Path(adapter_dir)

    valid_subs: list[tuple[list[Path], Path]] = []
    for grp in arms:
        gdir = root / grp
        if not gdir.exists():
            continue
        for sdir in sorted(p for p in gdir.iterdir() if p.is_dir()):
            ad_p = ad_root / f"{grp}_{sdir.name}_mou_baseline_schaefer200.npz"
            ses_paths = [sdir / f"{ses}_schaefer200.npz" for ses in sessions_ordered]
            if ad_p.exists() and all(p.exists() for p in ses_paths):
                valid_subs.append((ses_paths, ad_p))

    base_grp = _group_baseline_from_adapters([ad_p for _, ad_p in valid_subs], tr_sec=DS007022_TR_SEC)
    n_subj, n_t = len(valid_subs), len(sessions_ordered)
    subj_fc0 = np.empty((n_subj, n_t, 200, 200), dtype=np.float64)
    subj_alff = np.empty((n_subj, n_t, 200), dtype=np.float64)
    subj_asym = np.empty((n_subj, n_t, 200, 200), dtype=np.float64)

    for s_idx, (ses_paths, _) in enumerate(valid_subs):
        fc0_s, alff_s, asym_s = [], [], []
        for p in ses_paths:
            d = np.load(p, allow_pickle=True)
            fc0_s.append(np.asarray(d["fc0"], dtype=np.float64)[:200, :200])
            alff_s.append(np.asarray(d["alff"], dtype=np.float64)[:200])
            asym_s.append(np.asarray(d["fc_lag1_asym"], dtype=np.float64)[:200, :200])
        alff_arr = np.stack(alff_s, axis=0)
        subj_fc0[s_idx] = np.stack(fc0_s, axis=0)
        subj_alff[s_idx] = alff_arr / np.maximum(alff_arr[0], 1.0e-12)[None, :] * base_grp.theta[None, :]
        subj_asym[s_idx] = np.stack(asym_s, axis=0)

    drv = np.zeros(200, dtype=np.float64)
    drv[_bilateral_hand_sommot_nodes(atlas)] = +0.42
    u_tr = drive_to_u_ext(drv)
    ones = np.ones(200, dtype=np.float64)
    segs = [
        V8SegmentSpec(duration_days=7.0, u_ext_active=u_tr, mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0),
        V8SegmentSpec(duration_days=35.0, u_ext_active=u_tr, mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0),
        V8SegmentSpec(duration_days=49.0, u_ext_active=u_tr, mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0),
        V8SegmentSpec(duration_days=91.0, u_ext_active=u_tr, mode="pulsed", pulse_days=1.0 / 24.0, cycle_days=1.0),
        V8SegmentSpec(duration_days=75.0, u_ext_active=ones, mode="continuous"),
    ]
    return V8CohortObservation(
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
        target_nodes=list(SCHAEFER200_BILATERAL_SOMMOT),
        tr_sec=DS007022_TR_SEC,
        n_effective_scans=n_subj * 3,
        baseline_difference=True,
    )


def build_v8_scidata2025_cohort(
    arms: tuple[str, ...] = ("function_specific_10Hz_rTMS", "hand_hotspot_10Hz_rTMS"),
    cohort_id: str = "scidata2025_rtms",
    stim_mode: str = "linresp",
    is_focal_neuromod: bool = True,
    cache_root: str | Path = "data/parcellated/scidata2025_rtms",
    adapter_dir: str | Path = "results/v4/e2/adapters/scidata2025_rtms",
) -> V8CohortObservation:
    root, ad_root = Path(cache_root), Path(adapter_dir)
    manifest = json.loads((root / "manifest_scidata2025.json").read_text(encoding="utf-8"))

    valid_recs = []
    for rec in manifest.get("subjects", []):
        if rec.get("arm") not in arms:
            continue
        sub = rec["subject"]
        p_pre, p_post = root / sub / "pre_schaefer200.npz", root / sub / "post_schaefer200.npz"
        ad_p = ad_root / f"{sub}_mou_baseline_schaefer200.npz"
        if p_pre.exists() and p_post.exists() and ad_p.exists():
            valid_recs.append((rec, p_pre, p_post, ad_p))

    base_grp = _group_baseline_from_adapters([ad_p for _, _, _, ad_p in valid_recs], tr_sec=2.0)
    n_subj = len(valid_recs)
    subj_fc0 = np.zeros((n_subj, 2, 200, 200), dtype=np.float64)
    subj_alff = np.ones((n_subj, 2, 200), dtype=np.float64) * base_grp.theta[None, None, :]
    subj_asym = np.zeros((n_subj, 2, 200, 200), dtype=np.float64)
    target_counts = np.zeros(200, dtype=np.float64)

    for s_idx, (rec, p_pre, p_post, _) in enumerate(valid_recs):
        d_pre = np.load(p_pre, allow_pickle=True)
        d_post = np.load(p_post, allow_pickle=True)
        alff_pre = np.maximum(np.asarray(d_pre["alff"], dtype=np.float64)[:200], 1.0e-12)
        subj_fc0[s_idx, 0] = np.asarray(d_pre["fc0"], dtype=np.float64)[:200, :200]
        subj_fc0[s_idx, 1] = np.asarray(d_post["fc0"], dtype=np.float64)[:200, :200]
        subj_alff[s_idx, 0] = base_grp.theta
        subj_alff[s_idx, 1] = np.asarray(d_post["alff"], dtype=np.float64)[:200] / alff_pre * base_grp.theta
        subj_asym[s_idx, 0] = np.asarray(d_pre["fc_lag1_asym"], dtype=np.float64)[:200, :200]
        subj_asym[s_idx, 1] = np.asarray(d_post["fc_lag1_asym"], dtype=np.float64)[:200, :200]

        t_idx = rec.get("target_parcel_idx", [])
        if isinstance(t_idx, int):
            t_idx = [t_idx]
        for pid in t_idx:
            if 0 <= int(pid) < 200:
                target_counts[int(pid)] += 1.0
        for pid in rec.get("coil_spread_parcel_idx", []):
            if 0 <= int(pid) < 200 and int(pid) not in t_idx:
                target_counts[int(pid)] += 0.5

    if float(target_counts.max()) > 0:
        drive_profile = (target_counts / float(target_counts.max())) * PREREG_DRIVES["scidata2025_rtms"]
    else:
        drive_profile = np.zeros(200, dtype=np.float64)
        drive_profile[[23, 25]] = PREREG_DRIVES["scidata2025_rtms"]

    ones = np.ones(200, dtype=np.float64)
    u_sci = _stim_u_ext(
        base_grp, drive_profile, kappa_stim=0.55, is_focal_neuromod=is_focal_neuromod, stim_mode=stim_mode
    )
    segs = [V8SegmentSpec(duration_days=7.0, u_ext_active=u_sci, mode="pulsed", pulse_days=0.75 / 24.0, cycle_days=1.0)]
    return V8CohortObservation(
        cohort_id=cohort_id,
        baseline=base_grp,
        segments=segs,
        eval_indices=[1],
        pre_indices=[0],
        fc0_obs=subj_fc0.mean(axis=0),
        alff_obs=subj_alff.mean(axis=0),
        fc_lag_asym_obs=subj_asym.mean(axis=0),
        obs_u_ext=[ones, ones],
        has_active_obs_drive=False,
        subject_fc0_obs=subj_fc0,
        subject_alff_obs=subj_alff,
        subject_fc_lag_asym_obs=subj_asym,
        target_nodes=np.flatnonzero(drive_profile > 1.0e-6).tolist(),
        tr_sec=2.0,
        n_effective_scans=n_subj,
        baseline_difference=True,
    )


def build_v8_ds006693_cohort(
    arm: str = "aOFC",
    condition: str = "active_ctbs",
    cohort_id: str | None = None,
    stim_mode: str = "linresp",
    atlas: VolumetricSchaefer200Atlas | None = None,
    cache_root: str | Path = "data/v6_parcellated/ds006693",
    adapter_dir: str | Path = "results/v6/e2/adapters/ds006693",
) -> V8CohortObservation:
    atlas = atlas or VolumetricSchaefer200Atlas()
    root, ad_root = Path(cache_root), Path(adapter_dir)
    manifest = json.loads((root / "manifest_ds006693.json").read_text(encoding="utf-8"))
    arm_parcels = get_ds006693_arm_parcels(atlas)
    target_roles = ("active_CS_D1", "active_SC_D2") if condition == "active_ctbs" else ("sham_SS_D1", "sham_SS_D2")

    valid_subs: list[tuple[Path, list[Path], Path]] = []
    for rec in manifest.get("subjects", []):
        if not rec.get("qc_pass", False):
            continue
        if arm != "all" and rec.get("group") != arm:
            continue
        sub = rec["subject"]
        p_d0 = root / sub / "ses-D0_schaefer200.npz"
        ad_p = ad_root / f"{sub}_mou_baseline_schaefer200.npz"
        post_paths = sorted(
            root / sub / f"{ses}_schaefer200.npz"
            for ses, sinfo in rec.get("sessions", {}).items()
            if sinfo.get("role") in target_roles and (root / sub / f"{ses}_schaefer200.npz").exists()
        )
        if p_d0.exists() and ad_p.exists() and post_paths:
            valid_subs.append((p_d0, post_paths, ad_p))

    if not valid_subs:
        raise FileNotFoundError(f"No valid ds006693 subjects for arm={arm}, condition={condition}")

    base_grp = _group_baseline_from_adapters([ad_p for _, _, ad_p in valid_subs], tr_sec=DS006693_TR_SEC)
    n_subj = len(valid_subs)
    subj_fc0 = np.empty((n_subj, 3, 200, 200), dtype=np.float64)
    subj_alff = np.empty((n_subj, 3, 200), dtype=np.float64)
    subj_asym = np.empty((n_subj, 3, 200, 200), dtype=np.float64)

    for s_idx, (p_d0, post_paths, _) in enumerate(valid_subs):
        d0 = np.load(p_d0, allow_pickle=True)
        alff_pre = np.maximum(np.asarray(d0["alff"], dtype=np.float64)[:200], 1.0e-12)
        fc0_0 = np.asarray(d0["fc0"], dtype=np.float64)[:200, :200]
        as_0 = np.asarray(d0["fc_lag1_asym"], dtype=np.float64)[:200, :200]

        p_fc0s, p_alffs, p_asyms = [], [], []
        for pp in post_paths:
            dp = np.load(pp, allow_pickle=True)
            p_fc0s.append(np.asarray(dp["fc0"], dtype=np.float64)[:200, :200])
            p_alffs.append(np.asarray(dp["alff"], dtype=np.float64)[:200] / alff_pre * base_grp.theta)
            p_asyms.append(np.asarray(dp["fc_lag1_asym"], dtype=np.float64)[:200, :200])

        for t_i in (0, 1):
            subj_fc0[s_idx, t_i] = fc0_0
            subj_alff[s_idx, t_i] = base_grp.theta
            subj_asym[s_idx, t_i] = as_0
        subj_fc0[s_idx, 2] = np.mean(p_fc0s, axis=0)
        subj_alff[s_idx, 2] = np.mean(p_alffs, axis=0)
        subj_asym[s_idx, 2] = np.mean(p_asyms, axis=0)

    drive_amp = PREREG_DRIVES["ds006693_aOFC_cTBS"] if arm != "pOFC" else PREREG_DRIVES["ds006693_pOFC_cTBS"]
    if arm in ("aOFC", "pOFC"):
        ap = arm_parcels[arm]
        tms_nodes, net_nodes, target_nodes = ap["tms_spread_parcels"], ap["network_spread_parcels"], list(ap["circuit_parcels"])
    else:
        tms_nodes = sorted(set(arm_parcels["aOFC"]["tms_spread_parcels"]) | set(arm_parcels["pOFC"]["tms_spread_parcels"]))
        net_nodes = sorted(set(arm_parcels["aOFC"]["network_spread_parcels"]) | set(arm_parcels["pOFC"]["network_spread_parcels"]))
        target_nodes = sorted(set(tms_nodes) | set(net_nodes))

    if stim_mode == "linresp":
        b_stim = np.zeros(200, dtype=np.float64)
        b_stim[tms_nodes] = -1.0
        u_act, _ = compute_linear_response_u_ext(base_grp, b_stim, kappa_stim=0.55)
    else:
        drv = np.zeros(200, dtype=np.float64)
        for pid in net_nodes:
            drv[pid] = 0.5 * drive_amp
        for pid in tms_nodes:
            drv[pid] = drive_amp
        u_act = drive_to_u_ext(drv)

    ones = np.ones(200, dtype=np.float64)
    segs = [
        V8SegmentSpec(duration_days=20.0 / (24.0 * 60.0), u_ext_active=u_act, mode="continuous"),
        V8SegmentSpec(duration_days=15.0 / (24.0 * 60.0), u_ext_active=ones, mode="continuous"),
    ]
    cid = cohort_id or (f"ds006693_{arm}_cTBS" if condition == "active_ctbs" else "ds006693_sham_cTBS_control")
    return V8CohortObservation(
        cohort_id=cid,
        baseline=base_grp,
        segments=segs,
        eval_indices=[2],
        pre_indices=[0],
        fc0_obs=subj_fc0.mean(axis=0),
        alff_obs=subj_alff.mean(axis=0),
        fc_lag_asym_obs=subj_asym.mean(axis=0),
        obs_u_ext=[ones, ones, ones],
        has_active_obs_drive=False,
        subject_fc0_obs=subj_fc0,
        subject_alff_obs=subj_alff,
        subject_fc_lag_asym_obs=subj_asym,
        target_nodes=target_nodes,
        tr_sec=DS006693_TR_SEC,
        n_effective_scans=sum(len(pp) for _, pp, _ in valid_subs),
        baseline_difference=True,
    )


def build_v8_ds005598_cohort(
    paradigm: str = "reward_motor",
    atlas: VolumetricSchaefer200Atlas | None = None,
    cache_root: str | Path = "data/v6_parcellated/ds005598",
    adapter_dir: str | Path = "results/v6/e2/adapters/ds005598",
) -> V8CohortObservation:
    atlas = atlas or VolumetricSchaefer200Atlas()
    net = _schaefer_network_indices(atlas)
    root, ad_root = Path(cache_root), Path(adapter_dir)
    manifest = json.loads((root / "manifest_ds005598.json").read_text(encoding="utf-8"))

    if paradigm == "reward_motor":
        pre_run, post_run = "ses-01_RLbaseline", "ses-01_RLlearning"
        primary_nodes = net["LH_SomMot"]
        secondary_nodes = sorted(set(net["LH_DorsAttn"]) | set(net["Limbic_OFC"]))
        drive_amp = PREREG_DRIVES["ds005598_reward_motor"]
    elif paradigm == "visuomotor_rot":
        pre_run, post_run = "ses-02_rightbaseline", "ses-02_rightlearning"
        primary_nodes = net["LH_SomMot"]
        secondary_nodes = sorted(set(net["LH_DorsAttn"]) | set(net["RH_DorsAttn"]) | set(net["LH_Vis"]) | set(net["RH_Vis"]))
        drive_amp = PREREG_DRIVES["ds005598_visuomotor_rot"]
    else:
        raise ValueError(f"Unknown ds005598 paradigm '{paradigm}'")

    valid_subs: list[tuple[Path, Path, Path]] = []
    for rec in manifest.get("subjects", []):
        if not rec.get("qc_pass", False):
            continue
        sub = rec["subject"]
        p_pre, p_post = root / sub / f"{pre_run}_schaefer200.npz", root / sub / f"{post_run}_schaefer200.npz"
        ad_p = ad_root / f"{paradigm}_{sub}_mou_baseline_schaefer200.npz"
        if p_pre.exists() and p_post.exists() and ad_p.exists():
            valid_subs.append((p_pre, p_post, ad_p))

    if not valid_subs:
        raise FileNotFoundError(f"No complete ds005598 subjects for paradigm={paradigm}")

    base_grp = _group_baseline_from_adapters([ad_p for _, _, ad_p in valid_subs], tr_sec=DS005598_TR_SEC)
    n_subj = len(valid_subs)
    subj_fc0 = np.empty((n_subj, 3, 200, 200), dtype=np.float64)
    subj_alff = np.empty((n_subj, 3, 200), dtype=np.float64)
    subj_asym = np.empty((n_subj, 3, 200, 200), dtype=np.float64)

    for s_idx, (p_pre, p_post, _) in enumerate(valid_subs):
        d_pre, d_post = np.load(p_pre, allow_pickle=True), np.load(p_post, allow_pickle=True)
        alff_pre = np.maximum(np.asarray(d_pre["alff"], dtype=np.float64)[:200], 1.0e-12)
        fc0_0 = np.asarray(d_pre["fc0"], dtype=np.float64)[:200, :200]
        as_0 = np.asarray(d_pre["fc_lag1_asym"], dtype=np.float64)[:200, :200]
        for t_i in (0, 1):
            subj_fc0[s_idx, t_i] = fc0_0
            subj_alff[s_idx, t_i] = base_grp.theta
            subj_asym[s_idx, t_i] = as_0
        subj_fc0[s_idx, 2] = np.asarray(d_post["fc0"], dtype=np.float64)[:200, :200]
        subj_alff[s_idx, 2] = np.asarray(d_post["alff"], dtype=np.float64)[:200] / alff_pre * base_grp.theta
        subj_asym[s_idx, 2] = np.asarray(d_post["fc_lag1_asym"], dtype=np.float64)[:200, :200]

    drv = np.zeros(200, dtype=np.float64)
    for pid in secondary_nodes:
        drv[pid] = 0.5 * drive_amp
    for pid in primary_nodes:
        drv[pid] = drive_amp
    ones = np.ones(200, dtype=np.float64)
    segs = [
        V8SegmentSpec(duration_days=1.0 / 24.0, u_ext_active=drive_to_u_ext(drv), mode="continuous"),
        V8SegmentSpec(duration_days=10.0 / (24.0 * 60.0), u_ext_active=ones, mode="continuous"),
    ]
    return V8CohortObservation(
        cohort_id=f"ds005598_{paradigm}",
        baseline=base_grp,
        segments=segs,
        eval_indices=[2],
        pre_indices=[0],
        fc0_obs=subj_fc0.mean(axis=0),
        alff_obs=subj_alff.mean(axis=0),
        fc_lag_asym_obs=subj_asym.mean(axis=0),
        obs_u_ext=[ones, ones, ones],
        has_active_obs_drive=False,
        subject_fc0_obs=subj_fc0,
        subject_alff_obs=subj_alff,
        subject_fc_lag_asym_obs=subj_asym,
        target_nodes=sorted(set(primary_nodes) | set(secondary_nodes)),
        tr_sec=DS005598_TR_SEC,
        n_effective_scans=n_subj,
        baseline_difference=True,
    )


def _load_paired_two_scan_v8_cohort(
    cohort_id: str,
    parcellated_root: Path,
    manifest_path: Path,
    adapter_dir: Path,
    arm_label: str,
    pre_run: str,
    post_run: str,
    tr_sec: float,
    spread_nodes: list[int],
    polarity: float,
    kappa_stim: float,
    schedule_kind: str,
    duration_days: float,
    pulse_hours: float = 0.5,
    post_rest_hours: float = 10.0 / 60.0,
    is_focal_neuromod: bool = True,
    stim_mode: str = "linresp",
    has_active_obs_drive: bool = False,
    arm_filter: str | None = None,
    require_all_runs_qc: bool = False,
    group_adapter_override: Path | None = None,
) -> tuple[V8CohortObservation, list[dict[str, Any]]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    valid: list[tuple[dict[str, Any], Path, Path, Path]] = []
    for rec in manifest.get("subjects", []):
        qc_ok = rec.get("qc_pass_all_runs", False) if require_all_runs_qc else rec.get("qc_pass", False)
        if not qc_ok:
            continue
        if arm_filter is not None and rec.get("arm") != arm_filter:
            continue
        sub = rec["subject"]
        p_pre = parcellated_root / sub / f"{pre_run}_schaefer200.npz"
        p_post = parcellated_root / sub / f"{post_run}_schaefer200.npz"
        ad_p = adapter_dir / f"{arm_label}_{sub}_mou_baseline_schaefer200.npz"
        if not ad_p.exists():
            ad_p = adapter_dir / f"{sub}_mou_baseline_schaefer200.npz"
        if p_pre.exists() and p_post.exists() and ad_p.exists():
            valid.append((rec, p_pre, p_post, ad_p))

    if not valid:
        raise FileNotFoundError(f"No valid paired QC subjects found for {cohort_id}")

    grp_ad = group_adapter_override or (adapter_dir / f"{arm_label}_GROUP_mou_baseline_schaefer200.npz")
    base_grp = load_frozen_mou_baseline(grp_ad)
    n_s = len(valid)
    ones = np.ones(200, dtype=np.float64)

    b_stim = np.zeros(200, dtype=np.float64)
    b_stim[spread_nodes] = float(polarity) if abs(polarity) > 0 else 1.0
    u_act = _stim_u_ext(base_grp, b_stim, kappa_stim=kappa_stim, is_focal_neuromod=is_focal_neuromod, stim_mode=stim_mode)
    circuit_nodes = (
        list(spread_nodes)
        if not is_focal_neuromod or len(spread_nodes) >= 4
        else _frozen_j0_circuit_nodes(base_grp, spread_nodes, polarity, min_circuit_size=12)
    )

    if schedule_kind == "acute_30m_10m":
        segs = [
            V8SegmentSpec(duration_days=pulse_hours / 24.0, u_ext_active=u_act, mode="continuous"),
            V8SegmentSpec(duration_days=post_rest_hours / 24.0, u_ext_active=ones, mode="continuous"),
        ]
        n_t, eval_idx, obs_u = 3, [2], [ones, ones, ones]
    elif schedule_kind == "daily_pulsed":
        segs = [
            V8SegmentSpec(
                duration_days=float(duration_days), u_ext_active=u_act, mode="pulsed",
                pulse_days=pulse_hours / 24.0, cycle_days=1.0,
            )
        ]
        n_t, eval_idx, obs_u = 2, [1], [ones, ones]
    elif schedule_kind == "continuous_global":
        segs = [V8SegmentSpec(duration_days=float(duration_days), u_ext_active=u_act, mode="continuous")]
        n_t, eval_idx = 2, [1]
        obs_u = [ones, u_act] if has_active_obs_drive else [ones, ones]
    else:
        raise ValueError(f"Unknown schedule_kind '{schedule_kind}'")

    subj_fc0 = np.empty((n_s, n_t, 200, 200), dtype=np.float64)
    subj_alff = np.empty((n_s, n_t, 200), dtype=np.float64)
    subj_asym = np.empty((n_s, n_t, 200, 200), dtype=np.float64)
    sub_records: list[dict[str, Any]] = []

    for i, (rec, p_pre, p_post, ad_p) in enumerate(valid):
        d0, d1 = np.load(p_pre, allow_pickle=True), np.load(p_post, allow_pickle=True)
        alff0 = np.maximum(np.asarray(d0["alff"], dtype=np.float64)[:200], 1.0e-12)
        fc0_0 = np.asarray(d0["fc0"], dtype=np.float64)[:200, :200]
        as_0 = np.asarray(d0["fc_lag1_asym"], dtype=np.float64)[:200, :200]
        for t_i in range(n_t - 1):
            subj_fc0[i, t_i] = fc0_0
            subj_alff[i, t_i] = base_grp.theta
            subj_asym[i, t_i] = as_0
        subj_fc0[i, -1] = np.asarray(d1["fc0"], dtype=np.float64)[:200, :200]
        subj_alff[i, -1] = np.asarray(d1["alff"], dtype=np.float64)[:200] / alff0 * base_grp.theta
        subj_asym[i, -1] = np.asarray(d1["fc_lag1_asym"], dtype=np.float64)[:200, :200]
        sub_records.append({**rec, "adapter_path": str(ad_p), "sub_idx": i})

    coh = V8CohortObservation(
        cohort_id=cohort_id,
        baseline=base_grp,
        segments=segs,
        eval_indices=eval_idx,
        pre_indices=[0],
        fc0_obs=subj_fc0.mean(axis=0),
        alff_obs=subj_alff.mean(axis=0),
        fc_lag_asym_obs=subj_asym.mean(axis=0),
        obs_u_ext=obs_u,
        has_active_obs_drive=has_active_obs_drive,
        subject_fc0_obs=subj_fc0,
        subject_alff_obs=subj_alff,
        subject_fc_lag_asym_obs=subj_asym,
        target_nodes=circuit_nodes,
        tr_sec=tr_sec,
        n_effective_scans=n_s,
        baseline_difference=True,
    )
    return coh, sub_records


def build_v8_joint7_cohorts(
    stim_mode: str = "linresp", atlas: VolumetricSchaefer200Atlas | None = None
) -> list[V8CohortObservation]:
    atlas = atlas or VolumetricSchaefer200Atlas()
    return [
        build_v8_ds002766_cohort(),
        build_v8_ds007022_cohort(arms=("Braille", "Music"), cohort_id="ds007022_training", atlas=atlas),
        build_v8_scidata2025_cohort(stim_mode=stim_mode),
        build_v8_ds006693_cohort(arm="aOFC", condition="active_ctbs", stim_mode=stim_mode, atlas=atlas),
        build_v8_ds006693_cohort(arm="pOFC", condition="active_ctbs", stim_mode=stim_mode, atlas=atlas),
        build_v8_ds005598_cohort(paradigm="reward_motor", atlas=atlas),
        build_v8_ds005598_cohort(paradigm="visuomotor_rot", atlas=atlas),
    ]


def build_v8_joint11_extra_focal(
    stim_mode: str = "linresp", atlas: VolumetricSchaefer200Atlas | None = None
) -> tuple[list[V8CohortObservation], list[dict[str, Any]]]:
    atlas = atlas or VolumetricSchaefer200Atlas()
    tgt_map = get_v7_external_target_parcels(atlas)
    c_8064, recs_8064 = _load_paired_two_scan_v8_cohort(
        cohort_id="ds008064_trd_rtms",
        parcellated_root=Path("data/v7_parcellated/ds008064"),
        manifest_path=Path("data/v7_parcellated/ds008064/manifest_ds008064.json"),
        adapter_dir=Path("results/v7/e2/adapters/ds008064"),
        arm_label="trd_rtms",
        pre_run="ses-1_rest",
        post_run="ses-2_rest",
        tr_sec=DS008064_TR_SEC,
        spread_nodes=list(tgt_map["ds008064"]["spread_parcels"]),
        polarity=+1.0,
        kappa_stim=0.50,
        schedule_kind="daily_pulsed",
        duration_days=42.0,
        pulse_hours=0.5,
        is_focal_neuromod=True,
        stim_mode=stim_mode,
    )
    extra = [c_8064]
    for site in ("fro", "occ", "ctr"):
        c_s, _ = _load_paired_two_scan_v8_cohort(
            cohort_id=f"ds001927_{site}_1Hz_rTMS",
            parcellated_root=Path("data/v7_parcellated/ds001927"),
            manifest_path=Path("data/v7_parcellated/ds001927/manifest_ds001927.json"),
            adapter_dir=Path("results/v7/e2/adapters/ds001927"),
            arm_label=site,
            pre_run=f"ses-{site}_restpre",
            post_run=f"ses-{site}_restpost",
            tr_sec=DS001927_TR_SEC,
            spread_nodes=list(tgt_map["ds001927"][site]["spread_parcels"]),
            polarity=-1.0,
            kappa_stim=0.55,
            schedule_kind="acute_30m_10m",
            duration_days=0.5 / 24.0,
            pulse_hours=0.5,
            post_rest_hours=10.0 / 60.0,
            is_focal_neuromod=True,
            stim_mode=stim_mode,
        )
        extra.append(c_s)
    return extra, recs_8064


def build_v8_joint11_cohorts(
    stim_mode: str = "linresp", atlas: VolumetricSchaefer200Atlas | None = None
) -> list[V8CohortObservation]:
    atlas = atlas or VolumetricSchaefer200Atlas()
    j7 = build_v8_joint7_cohorts(stim_mode=stim_mode, atlas=atlas)
    ex4, _ = build_v8_joint11_extra_focal(stim_mode=stim_mode, atlas=atlas)
    return j7 + ex4


def build_v8_ds000201_sleep_boundary() -> V8CohortObservation:
    coh, _ = _load_paired_two_scan_v8_cohort(
        cohort_id="ds000201_sleep_deprivation",
        parcellated_root=Path("data/v7_parcellated/ds000201"),
        manifest_path=Path("data/v7_parcellated/ds000201/manifest_ds000201.json"),
        adapter_dir=Path("results/v7/e2/adapters/ds000201"),
        arm_label="full_sleep",
        pre_run="full_sleep_rest",
        post_run="sleep_deprived_rest",
        tr_sec=DS000201_TR_SEC,
        spread_nodes=list(range(200)),
        polarity=-1.0,
        kappa_stim=0.25,
        schedule_kind="continuous_global",
        duration_days=1.0,
        is_focal_neuromod=False,
        stim_mode="direct",
        has_active_obs_drive=True,
    )
    return coh


def build_v8_ds003037_cohorts(
    stim_mode: str = "linresp",
) -> dict[str, tuple[V8CohortObservation, list[dict[str, Any]]]]:
    e2 = json.loads(Path("results/v8/e2/v8_e2_adapters_report.json").read_text(encoding="utf-8"))
    spread = [int(x) for x in e2["arms"]["ds003037/active_rtms"]["target_nodes"]]
    root, man, ad = Path("data/v8_parcellated/ds003037"), Path("data/v8_parcellated/ds003037/ingest_qc_manifest.json"), Path("results/v8/e2/adapters/ds003037")
    specs = [
        ("active_rtms", "ds003037_active_rtms", "active_rtms", "ses-t0_rest", "ses-t1_rest", False),
        ("sham_rtms", "ds003037_sham_rtms", "sham_rtms", "ses-t0_rest", "ses-t1_rest", False),
        ("sham_to_active_crossover", "ds003037_sham_to_active_crossover", "sham_rtms", "ses-t1_rest", "ses-t14_rest", True),
    ]
    out: dict[str, tuple[V8CohortObservation, list[dict[str, Any]]]] = {}
    for key, cid, arm_lbl, pre_r, post_r, req_all in specs:
        out[key] = _load_paired_two_scan_v8_cohort(
            cohort_id=cid, parcellated_root=root, manifest_path=man, adapter_dir=ad,
            arm_label=arm_lbl, pre_run=pre_r, post_run=post_r, tr_sec=2.0,
            spread_nodes=spread, polarity=+1.0, kappa_stim=0.50,
            schedule_kind="daily_pulsed", duration_days=14.0, pulse_hours=0.5,
            is_focal_neuromod=True, stim_mode=stim_mode, arm_filter=arm_lbl, require_all_runs_qc=req_all,
        )
    return out


def build_v8_ds001408_cohorts(
    stim_mode: str = "linresp",
) -> dict[str, tuple[V8CohortObservation, list[dict[str, Any]]]]:
    e2 = json.loads(Path("results/v8/e2/v8_e2_adapters_report.json").read_text(encoding="utf-8"))
    spread = [int(x) for x in e2["arms"]["ds001408/active_nf"]["target_nodes"]]
    root, man, ad = Path("data/v8_parcellated/ds001408"), Path("data/v8_parcellated/ds001408/ingest_qc_manifest.json"), Path("results/v8/e2/adapters/ds001408")
    return {
        arm: _load_paired_two_scan_v8_cohort(
            cohort_id=f"ds001408_{arm}", parcellated_root=root, manifest_path=man, adapter_dir=ad,
            arm_label=arm, pre_run="ses-1preEEG_rest", post_run="ses-2postEEG_rest", tr_sec=2.0,
            spread_nodes=spread, polarity=+1.0, kappa_stim=0.40,
            schedule_kind="acute_30m_10m", duration_days=0.5 / 24.0, pulse_hours=0.5, post_rest_hours=10.0 / 60.0,
            is_focal_neuromod=True, stim_mode=stim_mode, arm_filter=arm,
        )
        for arm in ("active_nf", "sham_nf")
    }


def build_v8_ds004021_cohort() -> tuple[V8CohortObservation, list[dict[str, Any]]]:
    e2 = json.loads(Path("results/v8/e2/v8_e2_adapters_report.json").read_text(encoding="utf-8"))
    nodes = [int(x) for x in e2["arms"]["ds004021/visuomotor_adapt"]["target_nodes"]]
    root = Path("data/v8_parcellated/ds004021")
    man = json.loads((root / "ingest_qc_manifest.json").read_text(encoding="utf-8"))
    ad = Path("results/v8/e2/adapters/ds004021")
    runs = [
        "ses-01_rest_run-01", "ses-01_rest_run-02", "ses-01_rest_run-03",
        "ses-02_rest_run-01", "ses-02_rest_run-02", "ses-02_rest_run-03",
    ]
    base_grp = load_frozen_mou_baseline(ad / "visuomotor_adapt_GROUP_mou_baseline_schaefer200.npz")
    valid = []
    for rec in man.get("subjects", []):
        if not rec.get("qc_pass_all_runs", False):
            continue
        sub = rec["subject"]
        paths = [root / sub / f"{rn}_schaefer200.npz" for rn in runs]
        ad_p = ad / f"visuomotor_adapt_{sub}_mou_baseline_schaefer200.npz"
        if all(p.exists() for p in paths) and ad_p.exists():
            valid.append((rec, paths, ad_p))

    n_s = len(valid)
    subj_fc0 = np.empty((n_s, 6, 200, 200), dtype=np.float64)
    subj_alff = np.empty((n_s, 6, 200), dtype=np.float64)
    subj_asym = np.empty((n_s, 6, 200, 200), dtype=np.float64)
    sub_records = []
    for i, (rec, paths, ad_p) in enumerate(valid):
        alff0 = None
        for t_i, p in enumerate(paths):
            d = np.load(p, allow_pickle=True)
            subj_fc0[i, t_i] = np.asarray(d["fc0"], dtype=np.float64)[:200, :200]
            al = np.asarray(d["alff"], dtype=np.float64)[:200]
            if t_i == 0:
                alff0 = np.maximum(al, 1.0e-12)
                subj_alff[i, t_i] = base_grp.theta
            else:
                subj_alff[i, t_i] = al / alff0 * base_grp.theta
            subj_asym[i, t_i] = np.asarray(d["fc_lag1_asym"], dtype=np.float64)[:200, :200]
        sub_records.append({**rec, "adapter_path": str(ad_p), "sub_idx": i})

    ones = np.ones(200, dtype=np.float64)
    drv = np.zeros(200, dtype=np.float64)
    drv[nodes] = +0.45
    u_adapt = drive_to_u_ext(drv)
    segs = [
        V8SegmentSpec(duration_days=0.75 / 24.0, u_ext_active=u_adapt, mode="continuous"),
        V8SegmentSpec(duration_days=0.50 / 24.0, u_ext_active=ones, mode="continuous"),
        V8SegmentSpec(duration_days=22.5 / 24.0, u_ext_active=ones, mode="continuous"),
        V8SegmentSpec(duration_days=0.75 / 24.0, u_ext_active=u_adapt, mode="continuous"),
        V8SegmentSpec(duration_days=0.50 / 24.0, u_ext_active=ones, mode="continuous"),
    ]
    coh = V8CohortObservation(
        cohort_id="ds004021_visuomotor_adapt",
        baseline=base_grp,
        segments=segs,
        eval_indices=[1, 4],
        pre_indices=[0],
        fc0_obs=subj_fc0.mean(axis=0),
        alff_obs=subj_alff.mean(axis=0),
        fc_lag_asym_obs=subj_asym.mean(axis=0),
        obs_u_ext=[ones] * 6,
        has_active_obs_drive=False,
        subject_fc0_obs=subj_fc0,
        subject_alff_obs=subj_alff,
        subject_fc_lag_asym_obs=subj_asym,
        target_nodes=nodes,
        tr_sec=2.0,
        n_effective_scans=n_s * 2,
        baseline_difference=True,
    )
    return coh, sub_records
