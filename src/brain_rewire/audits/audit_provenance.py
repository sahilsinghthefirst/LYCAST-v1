from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from brain_rewire.data.atlas import (
    CAST_MAIN_TR_SEC,
    CAST_SUBJECTS,
    DS000201_TR_SEC,
    DS001408_T4P4_MNI,
    DS001927_MNI_TARGETS,
    DS001927_TR_SEC,
    DS003037_DLPFC_MNI,
    DS004021_VISUOMOTOR_SEEDS_MNI,
    DS005598_TR_SEC,
    DS006693_MNI_TARGETS,
    DS006693_TR_SEC,
    DS007022_TR_SEC,
    DS008064_DLPFC_MNI,
    DS008064_TR_SEC,
    MSC_EXCLUDED_OVERLAP_SUBJECTS,
    MSC_TR_SEC,
    SCHAEFER200_BILATERAL_SOMMOT,
    VolumetricSchaefer200Atlas,
    get_ds006693_arm_parcels,
    get_msc_false_alarm_subjects,
    get_v7_external_target_parcels,
    get_v8_external_target_parcels,
)
from brain_rewire.experiments.cohorts import (
    PREREG_DRIVES,
    _bilateral_hand_sommot_nodes,
    _schaefer_network_indices,
    build_v8_ds000201_sleep_boundary,
    build_v8_ds001408_cohorts,
    build_v8_ds002766_cohort,
    build_v8_ds003037_cohorts,
    build_v8_ds004021_cohort,
    build_v8_ds005598_cohort,
    build_v8_ds006693_cohort,
    build_v8_ds007022_cohort,
    build_v8_joint11_extra_focal,
    build_v8_scidata2025_cohort,
)
from brain_rewire.experiments.gate_b import PREREG_V8_OP_CFG, evaluate_v8_zeroshot
from brain_rewire.stc.inversion import V8CohortObservation
from brain_rewire.stc.operator import V8Parameters, V8SegmentSpec, V8TwoStageSTCOperator


def _load_json(rel: str) -> dict[str, Any]:
    return json.loads(Path(rel).read_text(encoding="utf-8"))


def build_provenance_table() -> list[dict[str, Any]]:
    m7022 = _load_json("data/parcellated/ds007022/manifest_ds007022.json")
    msci = _load_json("data/parcellated/scidata2025_rtms/manifest_scidata2025.json")
    m5598 = _load_json("data/v6_parcellated/ds005598/manifest_ds005598.json")
    m6693 = _load_json("data/v6_parcellated/ds006693/manifest_ds006693.json")
    m8064 = _load_json("data/v7_parcellated/ds008064/manifest_ds008064.json")
    m1927 = _load_json("data/v7_parcellated/ds001927/manifest_ds001927.json")
    m0201 = _load_json("data/v7_parcellated/ds000201/manifest_ds000201.json")
    m3037 = _load_json("data/v8_parcellated/ds003037/ingest_qc_manifest.json")
    m1408 = _load_json("data/v8_parcellated/ds001408/ingest_qc_manifest.json")
    m4021 = _load_json("data/v8_parcellated/ds004021/ingest_qc_manifest.json")

    cast_scans = sum(len(list((Path("data/parcellated/ds002766") / s).glob("ses-*_schaefer200.npz"))) for s in CAST_SUBJECTS)
    msc_subs = get_msc_false_alarm_subjects()
    msc_scans = sum(len(list((Path("data/parcellated/ds000224") / s).glob("ses-func*_schaefer200.npz"))) for s in msc_subs)

    ds7022_arm_counts = {k: len(v) for k, v in m7022["arms"].items()}
    ds7022_scans = sum(len(s["scans"]) for v in m7022["arms"].values() for s in v)
    sci_arms: dict[str, int] = {}
    for rec in msci["subjects"]:
        sci_arms[rec["arm"]] = sci_arms.get(rec["arm"], 0) + 1

    n_8064_madrs = sum(
        1 for r in m8064["subjects"]
        if r.get("qc_pass") and r.get("madrs_improvement") is not None and (r.get("madrs_pre") or 0) > 0
    )

    return [
        {
            "cohort": "ds002766",
            "doi": "10.18112/openneuro.ds002766.v3.0.2",
            "citation": "Newbold et al. (2020) Neuron",
            "tr_sec": "2.2 / 1.1",
            "source_space_registration": "Upstream CIFTI-2 fs_LR32k derivatives (.dtseries.nii) mapped via Schaefer-200 .dlabel.nii",
            "filtering_confounds": "Upstream precision-fMRI denoised CIFTI; parcel mean extraction",
            "motion_qc_threshold": "Upstream binary frame tmask (FD <= 0.2 mm in Newbold 2020)",
            "bids_enrolled_or_processed": 3,
            "qc_passed_subjects": 3,
            "group_counts_exact": "sub-cast1, sub-cast2, sub-cast3 (3 subjects; 124 total daily scans)",
            "total_scans": cast_scans,
            "notes": "sub-cast1 == sub-MSC02, sub-cast2 == sub-MSC06 (excluded from MSC control via Patch-3)",
        },
        {
            "cohort": "ds007022",
            "doi": "10.18112/openneuro.ds007022.v1.1.0",
            "citation": "OpenNeuro ds007022 v1.1.0 (LEARNING BRAIN, 26w Braille/Music)",
            "tr_sec": DS007022_TR_SEC,
            "source_space_registration": "fMRIPrep derivative space-MNI152NLin2009cAsym_desc-preproc_bold (direct affine lookup)",
            "filtering_confounds": "6 motion + WM + CSF + fMRIPrep DCT cosine high-pass (0.008 Hz); no extra low-pass",
            "motion_qc_threshold": "Framewise FD <= 0.50 mm (drop initial 4 frames; fallback if <35% kept); raw file >= 100 MB",
            "bids_enrolled_or_processed": 30,
            "qc_passed_subjects": 30,
            "group_counts_exact": f"Capped at max_per_arm={m7022['max_per_arm']}: Braille={ds7022_arm_counts['Braille']}, Music={ds7022_arm_counts['Music']} (20 active), Control={ds7022_arm_counts['Control']} (full BIDS snapshot has larger arm sizes; deterministic first-10/arm subset)",
            "total_scans": ds7022_scans,
            "notes": "Pre-registered V4 cap max_per_arm=10; sub-101/ses-0 excluded (<100 MB truncated file)",
        },
        {
            "cohort": "scidata2025_rtms",
            "doi": "10.57760/sciencedb.27771",
            "citation": "Scientific Data 2025 Focal 10 Hz Motor rTMS",
            "tr_sec": 2.0,
            "source_space_registration": "Native EPI -> MNI152 EPI template (12-DOF affine on baseline; 6-DOF rigid post->baseline); mean NCC=0.8725",
            "filtering_confounds": "Top-5 interior WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz 4th-order zero-phase Butterworth",
            "motion_qc_threshold": "DVARS MAD z > 3.5 spike scrubbing (drop initial frames); min MNI NCC=0.8366",
            "bids_enrolled_or_processed": msci["n_subjects"],
            "qc_passed_subjects": msci["n_subjects"],
            "group_counts_exact": ", ".join(f"{k}={v}" for k, v in sorted(sci_arms.items())) + " (31 active rTMS + 15 motor training control)",
            "total_scans": 2 * msci["n_subjects"],
            "notes": "Individualized coil MNI coordinates parsed from Target.docx",
        },
        {
            "cohort": "ds006693",
            "doi": "10.18112/openneuro.ds006693.v1.0.0",
            "citation": "Howard et al. (2020) Current Biology (OFC cTBS)",
            "tr_sec": DS006693_TR_SEC,
            "source_space_registration": "Native 2-echo EPI (TE=14.6, 39.04 ms) T2*-optimal combination; 12-DOF baseline->MNI (echo-2) + 6-DOF rigid within-subject; mean NCC=0.8362",
            "filtering_confounds": "Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth",
            "motion_qc_threshold": "DVARS MAD z > 3.5 spike scrub (drop 5 initial); MNI NCC >= 0.72, empty parcels <= 5",
            "bids_enrolled_or_processed": m6693["n_subjects_processed"],
            "qc_passed_subjects": m6693["n_subjects_qc_pass"],
            "group_counts_exact": f"Processed={m6693['n_subjects_processed']} (excl. missing D0: {m6693['excluded_missing_baseline_D0']}); QC pass={m6693['n_subjects_qc_pass']} (aOFC={m6693['n_aOFC_qc_pass']}, pOFC={m6693['n_pOFC_qc_pass']}; all 44 also have double-blind sham SS sessions)",
            "total_scans": m6693["total_sessions"],
            "notes": "Within-subject crossover: active cTBS (CS/SC) vs double-blind sham (SS)",
        },
        {
            "cohort": "ds005598",
            "doi": "10.18112/openneuro.ds005598.v1.0.0",
            "citation": "Areshenkoff et al. (2022) Nature Communications",
            "tr_sec": DS005598_TR_SEC,
            "source_space_registration": "Native EPI N4-lite bias-flattened 12-DOF affine baseline->MNI + 6-DOF rigid within-subject; mean NCC=0.8422",
            "filtering_confounds": "Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth",
            "motion_qc_threshold": "DVARS MAD z > 3.5 spike scrub (drop 5 initial); MNI NCC >= 0.72, empty parcels <= 5",
            "bids_enrolled_or_processed": m5598["n_subjects_processed"],
            "qc_passed_subjects": m5598["n_subjects_qc_pass"],
            "group_counts_exact": f"BIDS excl={len(m5598['excluded_by_bids_participants_tsv'])}, missing BOLD={len(m5598['excluded_missing_bold'])}, processed={m5598['n_subjects_processed']}, QC pass={m5598['n_subjects_qc_pass']} (same 36 subjects across reward_motor & visuomotor_rot; 26 matched behavioral CSV)",
            "total_scans": m5598["total_scans"],
            "notes": "Repeated-measures across ses-01 (reward motor) and ses-02 (visuomotor rotation)",
        },
        {
            "cohort": "ds008064",
            "doi": "10.18112/openneuro.ds008064.v1.0.0",
            "citation": "OpenNeuro ds008064 v1.0.0 (6-Week 10 Hz LH DLPFC rTMS in TRD)",
            "tr_sec": DS008064_TR_SEC,
            "source_space_registration": "Native EPI N4-lite 12-DOF affine baseline->MNI + 6-DOF rigid post->baseline; mean NCC=0.8261",
            "filtering_confounds": "Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth",
            "motion_qc_threshold": "6-DOF mean FD <= 0.50 mm + DVARS MAD z > 3.5 scrub + MNI NCC >= 0.78 + empty <= 5 + kept >= 60",
            "bids_enrolled_or_processed": m8064["n_subjects_processed"],
            "qc_passed_subjects": m8064["n_subjects_qc_pass"],
            "group_counts_exact": f"Processed/enrolled paired={m8064['n_subjects_processed']}, QC-passed={m8064['n_subjects_qc_pass']} (8 excluded by FD/NCC QC), QC-passed with valid MADRS={n_8064_madrs}",
            "total_scans": m8064["total_scans"],
            "notes": "ERRATA: Prior Table 3 listed processed n=23; actual QC-passed & analyzed sample is n=15 (all 15 have MADRS scores).",
        },
        {
            "cohort": "ds001927",
            "doi": "10.18112/openneuro.ds001927.v1.0.0",
            "citation": "OpenNeuro ds001927 (3-Site 1 Hz rTMS: frontal, occipital, control/TPJ)",
            "tr_sec": DS001927_TR_SEC,
            "source_space_registration": "Native EPI N4-lite 12-DOF affine baseline->MNI + 6-DOF rigid within-subject; mean NCC=0.8948",
            "filtering_confounds": "Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth",
            "motion_qc_threshold": "6-DOF mean FD <= 0.50 mm + DVARS MAD z > 3.5 scrub + MNI NCC >= 0.78 + empty <= 5 + kept >= 60",
            "bids_enrolled_or_processed": m1927["n_subjects_processed"],
            "qc_passed_subjects": m1927["n_subjects_qc_pass"],
            "group_counts_exact": f"Processed={m1927['n_subjects_processed']}, QC pass={m1927['n_subjects_qc_pass']} (same 23 subjects across fro, occ, ctr sessions; 6 scans/subject)",
            "total_scans": m1927["total_scans"],
            "notes": "PROTOCOL ERRATA: Published 1 Hz rTMS protocol is 20 min (1,200 pulses); cohorts.py simulated 30 min (sensitivity check included below).",
        },
        {
            "cohort": "ds003037",
            "doi": "10.18112/openneuro.ds003037.v1.0.0",
            "citation": "Garza-Villarreal et al. (2021) Biol Psychiatry CNNI (5 Hz rTMS in CUD)",
            "tr_sec": 2.0,
            "source_space_registration": "Native EPI N4-lite 12-DOF affine baseline->MNI + 6-DOF rigid within-subject; mean NCC=0.8451",
            "filtering_confounds": "Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth",
            "motion_qc_threshold": "6-DOF mean FD <= 0.50 mm + DVARS MAD z > 3.5 scrub + MNI NCC >= 0.78 + empty <= 5 + kept >= 60",
            "bids_enrolled_or_processed": m3037["n_subjects_processed"],
            "qc_passed_subjects": m3037["n_subjects_qc_pass"],
            "group_counts_exact": f"Processed=44, QC pass=41 (active_rtms=22/24, sham_rtms=19/20, sham->active t14 crossover=13/14)",
            "total_scans": m3037["total_scans"],
            "notes": "Untouched External Cohort 1 + Control 5 double-blind sham",
        },
        {
            "cohort": "ds001408",
            "doi": "10.18112/openneuro.ds001408.v1.0.2",
            "citation": "Dobrushina et al. (2020) Front Hum Neurosci (ILF EEG Neurofeedback)",
            "tr_sec": 2.0,
            "source_space_registration": "Native EPI N4-lite 12-DOF affine baseline->MNI + 6-DOF rigid within-subject; mean NCC=0.8757",
            "filtering_confounds": "Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth",
            "motion_qc_threshold": "6-DOF mean FD <= 0.50 mm + DVARS MAD z > 3.5 scrub + MNI NCC >= 0.78 + empty <= 5 + kept >= 60",
            "bids_enrolled_or_processed": m1408["n_subjects_processed"],
            "qc_passed_subjects": m1408["n_subjects_qc_pass"],
            "group_counts_exact": f"Processed=52, QC pass=52 (active_nf=26/26, sham_nf=26/26)",
            "total_scans": m1408["total_scans"],
            "notes": "Untouched External Cohort 2 + Control 6 double-blind sham",
        },
        {
            "cohort": "ds004021",
            "doi": "10.18112/openneuro.ds004021.v1.0.1",
            "citation": "Standage/Nashed/Flanagan/Gallivan (2023/2025) 2-Day Visuomotor Rotation",
            "tr_sec": 2.0,
            "source_space_registration": "Native EPI N4-lite 12-DOF affine baseline->MNI + 6-DOF rigid within-subject; mean NCC=0.8453",
            "filtering_confounds": "Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth",
            "motion_qc_threshold": "6-DOF mean FD <= 0.50 mm + DVARS MAD z > 3.5 scrub + MNI NCC >= 0.78 + empty <= 5 + kept >= 60",
            "bids_enrolled_or_processed": m4021["n_subjects_processed"],
            "qc_passed_subjects": m4021["n_subjects_qc_pass"],
            "group_counts_exact": f"Processed=32, QC pass all 6 runs=32 (192 total scans: D1 pre/adapt/wash + D2 pre/adapt/wash)",
            "total_scans": m4021["total_scans"],
            "notes": "Untouched External Cohort 3 (6-run tag vs structural consolidation trace)",
        },
        {
            "cohort": "ds000201",
            "doi": "10.18112/openneuro.ds000201.v1.0.3",
            "citation": "Nilsonne et al. (2017) Sci Rep (Stockholm Sleepy Brain: 3 h partial sleep restriction)",
            "tr_sec": DS000201_TR_SEC,
            "source_space_registration": "Native EPI N4-lite 12-DOF affine baseline->MNI + 6-DOF rigid within-subject; mean NCC=0.8831",
            "filtering_confounds": "Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth",
            "motion_qc_threshold": "6-DOF mean FD <= 0.50 mm + DVARS MAD z > 3.5 scrub + MNI NCC >= 0.78 + empty <= 5 + kept >= 60",
            "bids_enrolled_or_processed": m0201["n_subjects_processed"],
            "qc_passed_subjects": m0201["n_subjects_qc_pass"],
            "group_counts_exact": f"Processed=80, QC pass paired={m0201['n_subjects_qc_pass']} (within-subject full sleep vs sleep-restricted crossover)",
            "total_scans": m0201["total_scans"],
            "notes": "PROTOCOL ERRATA: Published Stockholm Sleepy Brain protocol is 3 h partial sleep restriction (not 24 h total deprivation); cohorts.py simulated 24 h (sensitivity check included below).",
        },
        {
            "cohort": "ds000224",
            "doi": "10.18112/openneuro.ds000224.v1.0.3",
            "citation": "Gordon et al. (2017) Neuron (Midnight Scan Club)",
            "tr_sec": MSC_TR_SEC,
            "source_space_registration": "Upstream CIFTI-2 fs_LR32k derivatives mapped via Schaefer-200 .dlabel.nii",
            "filtering_confounds": "Upstream precision-fMRI denoised CIFTI; parcel mean extraction",
            "motion_qc_threshold": "Upstream binary frame tmask (FD <= 0.2 mm); Patch-3 excludes sub-MSC02 & sub-MSC06",
            "bids_enrolled_or_processed": 10,
            "qc_passed_subjects": len(msc_subs),
            "group_counts_exact": f"10 enrolled, 2 excluded via Patch-3 ({sorted(MSC_EXCLUDED_OVERLAP_SUBJECTS.keys())}), 8 non-overlapping subjects x 10 sessions",
            "total_scans": msc_scans,
            "notes": "Control 4 stationary control + Fingerprinting cohort 1 + MSC group MOU prior",
        },
    ]


def build_drive_parameter_table(atlas: VolumetricSchaefer200Atlas) -> dict[str, Any]:
    e2 = _load_json("results/v8/e2/v8_e2_adapters_report.json")
    arm66 = get_ds006693_arm_parcels(atlas)
    v7t = get_v7_external_target_parcels(atlas)
    v8t = get_v8_external_target_parcels(atlas)
    net = _schaefer_network_indices(atlas)

    c_cast = build_v8_ds002766_cohort()
    c_7022 = build_v8_ds007022_cohort(atlas=atlas)
    c_sci = build_v8_scidata2025_cohort(stim_mode="linresp")
    c_aofc = build_v8_ds006693_cohort(arm="aOFC", stim_mode="linresp", atlas=atlas)
    c_pofc = build_v8_ds006693_cohort(arm="pOFC", stim_mode="linresp", atlas=atlas)
    c_rew = build_v8_ds005598_cohort(paradigm="reward_motor", atlas=atlas)
    c_rot = build_v8_ds005598_cohort(paradigm="visuomotor_rot", atlas=atlas)
    ex4, _ = build_v8_joint11_extra_focal(stim_mode="linresp", atlas=atlas)
    c_sleep = build_v8_ds000201_sleep_boundary()
    ds3037 = build_v8_ds003037_cohorts("linresp")
    ds1408 = build_v8_ds001408_cohorts("linresp")
    c_4021, _ = build_v8_ds004021_cohort()

    hand_bilat = _bilateral_hand_sommot_nodes(atlas)
    rows = [
        {
            "cohort_id": "ds002766_cast",
            "role": "Joint-7",
            "stim_physics": "direct (behavioral disuse)",
            "sign": -1,
            "amplitude_coded": PREREG_DRIVES["ds002766_cast"],
            "amplitude_note": "Matches PREREG_DRIVES (-0.65); active drive during cast scans (has_active_obs_drive=True)",
            "duration": "13 d cast (of 14 d) + 10 d post-cast recovery",
            "duty_cycle": "1.000 (24/7 continuous)",
            "target_mni": "Individual precast motor localizer (LH SM1 hand)",
            "stim_parcel_ids": list(c_cast.target_nodes or []),
            "readout_circuit_parcel_ids": list(c_cast.target_nodes or []),
        },
        {
            "cohort_id": "ds007022_training",
            "role": "Joint-7 (+Control 1)",
            "stim_physics": "direct (behavioral skill)",
            "sign": +1,
            "amplitude_coded": +0.42,
            "amplitude_note": f"DISCREPANCY FLAGGED: PREREG_DRIVES dict lists {PREREG_DRIVES['ds007022_training']:+.2f}, but build_v8_ds007022_cohort() line 306 sets drv[hand_sommot]=+0.42",
            "duration": "182 d pulsed (ses-0..ses-4; eval ses-2,3,4 = 42,91,182 d) + 75 d follow-up",
            "duty_cycle": "1.0 h / 24.0 h (0.0417)",
            "target_mni": "Bilateral hand SM1 spheres: [-38,-22,56] & [+38,-22,56] (r=20 mm) intersected with SomMot",
            "stim_parcel_ids": hand_bilat,
            "readout_circuit_parcel_ids": list(SCHAEFER200_BILATERAL_SOMMOT),
        },
        {
            "cohort_id": "scidata2025_rtms",
            "role": "Joint-7 (+Control 2)",
            "stim_physics": "linresp (focal rTMS); direct on Control 2",
            "sign": +1,
            "amplitude_coded": 0.55,
            "amplitude_note": f"kappa_stim=0.55 in build_v8_scidata2025_cohort() line 395 (drive_profile normalized by max; PREREG_DRIVES={PREREG_DRIVES['scidata2025_rtms']:+.2f} only scales relative weights)",
            "duration": "7 d daily pulsed",
            "duty_cycle": "0.75 h (45 min) / 24.0 h (0.03125)",
            "target_mni": "Subject-individualized Target.docx MNI coords (weighted group target + coil spread)",
            "stim_parcel_ids": list(c_sci.target_nodes or []),
            "readout_circuit_parcel_ids": list(c_sci.target_nodes or []),
        },
        {
            "cohort_id": "ds006693_aOFC_cTBS",
            "role": "Joint-7 (+Control 3 sham)",
            "stim_physics": "linresp (focal cTBS)",
            "sign": -1,
            "amplitude_coded": -0.55,
            "amplitude_note": "kappa_stim=0.55, b_stim[tms_nodes]=-1.0 (matches PREREG_DRIVES=-0.55)",
            "duration": "20 min active + 15 min post-rest",
            "duty_cycle": "Acute single session (20m on / 15m rest)",
            "target_mni": f"TMS {DS006693_MNI_TARGETS['aOFC']['tms_mni']} (r=15 mm); OFC seed {DS006693_MNI_TARGETS['aOFC']['network_seed_mni']} (r=20 mm)",
            "stim_parcel_ids": list(arm66["aOFC"]["tms_spread_parcels"]),
            "readout_circuit_parcel_ids": list(c_aofc.target_nodes or []),
        },
        {
            "cohort_id": "ds006693_pOFC_cTBS",
            "role": "Joint-7 (+Control 3 sham)",
            "stim_physics": "linresp (focal cTBS)",
            "sign": -1,
            "amplitude_coded": -0.55,
            "amplitude_note": "kappa_stim=0.55, b_stim[tms_nodes]=-1.0 (matches PREREG_DRIVES=-0.55)",
            "duration": "20 min active + 15 min post-rest",
            "duty_cycle": "Acute single session (20m on / 15m rest)",
            "target_mni": f"TMS {DS006693_MNI_TARGETS['pOFC']['tms_mni']} (r=15 mm); OFC seed {DS006693_MNI_TARGETS['pOFC']['network_seed_mni']} (r=20 mm)",
            "stim_parcel_ids": list(arm66["pOFC"]["tms_spread_parcels"]),
            "readout_circuit_parcel_ids": list(c_pofc.target_nodes or []),
        },
        {
            "cohort_id": "ds005598_reward_motor",
            "role": "Joint-7",
            "stim_physics": "direct (behavioral motor)",
            "sign": +1,
            "amplitude_coded": PREREG_DRIVES["ds005598_reward_motor"],
            "amplitude_note": "Primary LH_SomMot=+0.40, secondary LH_DorsAttn+Limbic_OFC=+0.20 (0.5x)",
            "duration": "60 min active + 10 min post-rest",
            "duty_cycle": "Acute single session (60m on / 10m rest)",
            "target_mni": "Schaefer-200 networks: LH_SomMot (primary) + LH_DorsAttn & Limbic_OFC (0.5x)",
            "stim_parcel_ids": sorted(set(net["LH_SomMot"]) | set(net["LH_DorsAttn"]) | set(net["Limbic_OFC"])),
            "readout_circuit_parcel_ids": list(c_rew.target_nodes or []),
        },
        {
            "cohort_id": "ds005598_visuomotor_rot",
            "role": "Joint-7",
            "stim_physics": "direct (behavioral motor)",
            "sign": +1,
            "amplitude_coded": PREREG_DRIVES["ds005598_visuomotor_rot"],
            "amplitude_note": "Primary LH_SomMot=+0.40, secondary bilateral DorsAttn+Vis=+0.20 (0.5x)",
            "duration": "60 min active + 10 min post-rest",
            "duty_cycle": "Acute single session (60m on / 10m rest)",
            "target_mni": "Schaefer-200 networks: LH_SomMot (primary) + bilateral DorsAttn & Vis (0.5x)",
            "stim_parcel_ids": list(c_rot.target_nodes or []),
            "readout_circuit_parcel_ids": list(c_rot.target_nodes or []),
        },
        {
            "cohort_id": "ds008064_trd_rtms",
            "role": "Joint-11 Focal",
            "stim_physics": "linresp (focal rTMS)",
            "sign": +1,
            "amplitude_coded": +0.50,
            "amplitude_note": "kappa_stim=0.50 (lower than 0.55 used in scidata2025/ds006693/ds001927)",
            "duration": "42 d (6 weeks) daily pulsed",
            "duty_cycle": "0.50 h (30 min) / 24.0 h (0.0208)",
            "target_mni": f"LH DLPFC {DS008064_DLPFC_MNI} (r=20 mm)",
            "stim_parcel_ids": list(v7t["ds008064"]["spread_parcels"]),
            "readout_circuit_parcel_ids": list(ex4[0].target_nodes or []),
        },
    ]
    for idx_s, site in enumerate(("fro", "occ", "ctr"), start=1):
        rows.append(
            {
                "cohort_id": f"ds001927_{site}_1Hz_rTMS",
                "role": "Joint-11 Focal",
                "stim_physics": "linresp (focal 1 Hz rTMS)",
                "sign": -1,
                "amplitude_coded": -0.55,
                "amplitude_note": "kappa_stim=0.55, polarity=-1.0; readout expanded to >=12 nodes via frozen J0 if <4 spread parcels",
                "duration": "Coded: 30 min active + 10 min post-rest (Published protocol: 20 min)",
                "duty_cycle": "Acute single session (30m coded vs 20m published)",
                "target_mni": f"{DS001927_MNI_TARGETS[site]['label']} {DS001927_MNI_TARGETS[site]['mni']} (r=18 mm)",
                "stim_parcel_ids": list(v7t["ds001927"][site]["spread_parcels"]),
                "readout_circuit_parcel_ids": list(ex4[idx_s].target_nodes or []),
            }
        )
    rows += [
        {
            "cohort_id": "ds003037_active_rtms (+sham/xov)",
            "role": "Untouched External 1 (+Control 5)",
            "stim_physics": "linresp (focal 5 Hz rTMS)",
            "sign": +1,
            "amplitude_coded": +0.50,
            "amplitude_note": "kappa_stim=0.50, polarity=+1.0",
            "duration": "14 d (2 weeks) daily pulsed",
            "duty_cycle": "0.50 h (30 min) / 24.0 h (0.0208)",
            "target_mni": f"LH DLPFC Beam F3 {DS003037_DLPFC_MNI} (r=20 mm)",
            "stim_parcel_ids": [int(x) for x in e2["arms"]["ds003037/active_rtms"]["target_nodes"]],
            "readout_circuit_parcel_ids": list(ds3037["active_rtms"][0].target_nodes or []),
        },
        {
            "cohort_id": "ds001408_active_nf (+sham)",
            "role": "Untouched External 2 (+Control 6)",
            "stim_physics": "linresp (focal ILF EEG NF)",
            "sign": +1,
            "amplitude_coded": +0.40,
            "amplitude_note": "kappa_stim=0.40 (lowest focal neuromod amplitude), polarity=+1.0",
            "duration": "30 min active + 10 min post-rest",
            "duty_cycle": "Acute single session (30m on / 10m rest)",
            "target_mni": f"RH T4-P4 bipolar pair {v8t['ds001408']['mni_pair']} (r=18 mm)",
            "stim_parcel_ids": [int(x) for x in e2["arms"]["ds001408/active_nf"]["target_nodes"]],
            "readout_circuit_parcel_ids": list(ds1408["active_nf"][0].target_nodes or []),
        },
        {
            "cohort_id": "ds004021_visuomotor_adapt",
            "role": "Untouched External 3",
            "stim_physics": "direct (behavioral motor)",
            "sign": +1,
            "amplitude_coded": +0.45,
            "amplitude_note": "Direct drv[nodes]=+0.45 (higher than ds005598 +0.40)",
            "duration": "2-day 6-run: 45m adapt + 30m wash + 22.5h overnight + 45m adapt + 30m wash",
            "duty_cycle": "Two 45 min active blocks across 24 h",
            "target_mni": str({k: v[0] for k, v in DS004021_VISUOMOTOR_SEEDS_MNI.items()}),
            "stim_parcel_ids": [int(x) for x in e2["arms"]["ds004021/visuomotor_adapt"]["target_nodes"]],
            "readout_circuit_parcel_ids": list(c_4021.target_nodes or []),
        },
        {
            "cohort_id": "ds000201_sleep_deprivation",
            "role": "Global Arousal Boundary",
            "stim_physics": "direct (continuous global)",
            "sign": -1,
            "amplitude_coded": -0.25,
            "amplitude_note": "Uniform global drive=-0.25 across all 200 parcels; has_active_obs_drive=True",
            "duration": "Coded: 24 h (1.0 d) continuous (Published protocol: 3 h partial sleep restriction)",
            "duty_cycle": "1.000 continuous",
            "target_mni": "Whole-brain uniform (all 200 parcels)",
            "stim_parcel_ids": "0..199 (all 200)",
            "readout_circuit_parcel_ids": "0..199 (all 200)",
        },
    ]

    amps = [abs(float(r["amplitude_coded"])) for r in rows]
    return {
        "constants_vary_across_cohorts": len(set(round(a, 4) for a in amps)) > 1,
        "unique_abs_amplitudes": sorted(set(round(a, 4) for a in amps)),
        "notable_discrepancies": [
            "Drive amplitudes are NOT a single constant across cohorts: |amp| spans {0.25, 0.40, 0.42, 0.45, 0.50, 0.55, 0.65}.",
            "ds007022_training: PREREG_DRIVES dict lists +0.30, whereas build_v8_ds007022_cohort() hardcodes +0.42 on bilateral hand SomMot.",
            "scidata2025_rtms: PREREG_DRIVES dict lists +0.45, whereas build_v8_scidata2025_cohort() passes kappa_stim=0.55 into _stim_u_ext (which normalizes b_stim).",
            "ds001927: cohorts.py simulated 30 min (pulse_hours=0.5) vs. published 20 min 1 Hz rTMS.",
            "ds000201: cohorts.py simulated 24 h (duration_days=1.0) vs. published 3 h partial sleep restriction (Stockholm Sleepy Brain).",
        ],
        "rows": rows,
    }


def run_protocol_sensitivity(atlas: VolumetricSchaefer200Atlas) -> dict[str, Any]:
    e3 = _load_json("results/v8/e3/v8_e3_joint_inversion_report.json")
    op = V8TwoStageSTCOperator(PREREG_V8_OP_CFG, max_doubling_iters=24, tol=1.0e-10)
    params_map = {
        "J7_M3_STC_Core": V8Parameters(**e3["joint7_nested_inversion"]["models"]["M3_STC_Core"]["params"]),
        "J11_M3_STC_Core": V8Parameters(**e3["joint11_nested_inversion"]["models"]["M3_STC_Core"]["params"]),
    }

    ex4, _ = build_v8_joint11_extra_focal(stim_mode="linresp", atlas=atlas)
    ds1927_cohs = ex4[1:]
    c_sleep = build_v8_ds000201_sleep_boundary()

    def _clone_duration(coh: V8CohortObservation, seg0_days: float) -> V8CohortObservation:
        segs = [
            V8SegmentSpec(
                duration_days=seg0_days,
                u_ext_active=coh.segments[0].u_ext_active,
                mode=coh.segments[0].mode,
                pulse_days=coh.segments[0].pulse_days,
                cycle_days=coh.segments[0].cycle_days,
            )
        ] + list(coh.segments[1:])
        return V8CohortObservation(
            cohort_id=coh.cohort_id, baseline=coh.baseline, segments=segs,
            eval_indices=coh.eval_indices, pre_indices=coh.pre_indices,
            fc0_obs=coh.fc0_obs, alff_obs=coh.alff_obs, fc_lag_asym_obs=coh.fc_lag_asym_obs,
            obs_u_ext=coh.obs_u_ext, has_active_obs_drive=coh.has_active_obs_drive,
            subject_fc0_obs=coh.subject_fc0_obs, subject_alff_obs=coh.subject_alff_obs,
            subject_fc_lag_asym_obs=coh.subject_fc_lag_asym_obs, target_nodes=coh.target_nodes,
            tr_sec=coh.tr_sec, n_effective_scans=coh.n_effective_scans,
            channel_weights=coh.channel_weights, baseline_difference=coh.baseline_difference,
        )

    def _diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
        alff_gain_a = 100.0 * (a["alff_mse_frozen"] - a["alff_mse_pred"]) / max(a["alff_mse_frozen"], 1e-12)
        alff_gain_b = 100.0 * (b["alff_mse_frozen"] - b["alff_mse_pred"]) / max(b["alff_mse_frozen"], 1e-12)
        return {
            "coded_wb_mse_pct_gain": a["wb_mse_pct_gain"],
            "corrected_wb_mse_pct_gain": b["wb_mse_pct_gain"],
            "delta_wb_mse_pct_gain": round(b["wb_mse_pct_gain"] - a["wb_mse_pct_gain"], 4),
            "coded_tgt_mse_pct_gain": a["tgt_mse_pct_gain"],
            "corrected_tgt_mse_pct_gain": b["tgt_mse_pct_gain"],
            "delta_tgt_mse_pct_gain": round(b["tgt_mse_pct_gain"] - a["tgt_mse_pct_gain"], 4),
            "coded_cos_wb": a["cos_sim_wb"],
            "corrected_cos_wb": b["cos_sim_wb"],
            "delta_cos_wb": round(b["cos_sim_wb"] - a["cos_sim_wb"], 4),
            "coded_alff_mse_pct_gain": round(alff_gain_a, 3),
            "corrected_alff_mse_pct_gain": round(alff_gain_b, 3),
            "delta_alff_mse_pct_gain": round(alff_gain_b - alff_gain_a, 3),
            "coded_end_g_tgt": a["end_g_target_mean"],
            "corrected_end_g_tgt": b["end_g_target_mean"],
        }

    out: dict[str, Any] = {
        "ds001927_coded_pulse_min": round(ds1927_cohs[0].segments[0].duration_days * 24.0 * 60.0, 2),
        "ds001927_corrected_pulse_min": 20.0,
        "ds000201_coded_duration_hr": round(c_sleep.segments[0].duration_days * 24.0, 2),
        "ds000201_corrected_duration_hr": 3.0,
        "ds001927_30m_vs_20m": {},
        "ds000201_24h_vs_3h": {},
    }
    for pname, pv in params_map.items():
        out["ds001927_30m_vs_20m"][pname] = {}
        for c in ds1927_cohs:
            ev_30 = evaluate_v8_zeroshot(c, pv, op)
            ev_20 = evaluate_v8_zeroshot(_clone_duration(c, 20.0 / (24.0 * 60.0)), pv, op)
            out["ds001927_30m_vs_20m"][pname][c.cohort_id] = _diff(ev_30, ev_20)
        ev_24 = evaluate_v8_zeroshot(c_sleep, pv, op)
        ev_3 = evaluate_v8_zeroshot(_clone_duration(c_sleep, 3.0 / 24.0), pv, op)
        out["ds000201_24h_vs_3h"][pname] = _diff(ev_24, ev_3)
    return out


def reconcile_table10_loio() -> dict[str, Any]:
    e4 = _load_json("results/v8/e4/v8_e4_loio_controls_report.json")
    out: dict[str, Any] = {}
    for split_key in ("loio_joint7_7fold", "loio_joint11_11fold"):
        folds = e4[split_key]
        n = len(folds)
        out[split_key] = {}
        for eval_key in ("eval_winner_ebic", "eval_M4_Unified_Sym", "eval_M5_Unified_Directed"):
            vals = [v[eval_key] for v in folds.values()]
            out[split_key][eval_key] = {
                "n_folds": n,
                "wb_mse_pass": sum(1 for x in vals if x["wb_beats_frozen"]),
                "tgt_mse_pass": sum(1 for x in vals if x["tgt_beats_frozen"]),
                "redistr_pass": sum(1 for x in vals if x["redistr_beats_frozen"]),
                "alff_pass": sum(1 for x in vals if x["alff_beats_frozen"]),
                "pos_cos_wb": sum(1 for x in vals if x["cos_sim_wb"] > 0.0),
                "pos_cos_tgt": sum(1 for x in vals if x["cos_sim_tgt"] > 0.0),
                "tgt_sign_match": sum(1 for x in vals if x["tgt_sign_match"]),
                "union_wb_or_tgt_or_redistr": sum(
                    1 for x in vals if (x["wb_beats_frozen"] or x["tgt_beats_frozen"] or x["redistr_beats_frozen"])
                ),
                "median_wb_mse_pct_gain": round(float(np.median([x["wb_mse_pct_gain"] for x in vals])), 3),
                "median_tgt_mse_pct_gain": round(float(np.median([x["tgt_mse_pct_gain"] for x in vals])), 3),
                "median_cos_wb": round(float(np.median([x["cos_sim_wb"] for x in vals])), 4),
            }
    out["monograph_erratum_note"] = (
        "Prior monograph text wrote '9/11 targeted wins and 10/11 spatial wins' for M4 in 11-fold LOIO. "
        "Exact JSON reconciliation: M4 achieves 9/11 Tgt MSE wins, 7/11 WB MSE wins, 8/11 Redistr wins, "
        "8/11 positive WB cosines, and 10/11 for the composite union (WB OR Tgt OR Redistr); "
        "M5 achieves 7/11 WB, 7/11 Tgt, 8/11 Redistr, 8/11 positive WB cosines, and 9/11 union. "
        "Monograph Rev2 replaces '10/11 spatial wins' with exact channel-by-channel counts and medians."
    )
    return out


def main() -> None:
    atlas = VolumetricSchaefer200Atlas()
    prov = build_provenance_table()
    drives = build_drive_parameter_table(atlas)
    sens = run_protocol_sensitivity(atlas)
    tab10 = reconcile_table10_loio()

    report = {
        "audit": "Audit 1: Provenance, Preprocessing, Drive Settings, Protocol Sensitivity & Table 10 Reconciliation",
        "provenance_12_cohorts": prov,
        "drive_parameters": drives,
        "protocol_sensitivity_check": sens,
        "table10_loio_reconciliation": tab10,
    }
    out_dir = Path("results/v8_audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "provenance_and_drives.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = ["# Audit 1 — Provenance, Drive Parameters, Protocol Sensitivity & Table 10 Reconciliation\n"]
    md.append("## 1. 12-Cohort Preprocessing & BIDS Provenance\n")
    md.append("| Cohort | DOI | TR (s) | Enrolled/Proc | QC Pass | Scans | Source Space & Registration | Filtering / Confounds | Motion / QC |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :--- |")
    for r in prov:
        md.append(
            f"| `{r['cohort']}` | `{r['doi']}` | {r['tr_sec']} | {r['bids_enrolled_or_processed']} | {r['qc_passed_subjects']} | {r['total_scans']} "
            f"| {r['source_space_registration']} | {r['filtering_confounds']} | {r['motion_qc_threshold']} |"
        )
    md.append("\n## 2. Per-Cohort Drive Parameters (`constants_vary_across_cohorts = True`)\n")
    md.append("| Cohort | Physics | Sign | Coded Amp | Duration / Duty | #Stim / #Readout Parcels | Discrepancy / Note |")
    md.append("| :--- | :--- | :---: | :---: | :--- | :---: | :--- |")
    for r in drives["rows"]:
        n_st = len(r["stim_parcel_ids"]) if isinstance(r["stim_parcel_ids"], list) else 200
        n_rd = len(r["readout_circuit_parcel_ids"]) if isinstance(r["readout_circuit_parcel_ids"], list) else 200
        md.append(
            f"| `{r['cohort_id']}` | {r['stim_physics']} | {r['sign']:+d} | {r['amplitude_coded']:+.2f} | {r['duration']} ({r['duty_cycle']}) | {n_st} / {n_rd} | {r['amplitude_note']} |"
        )
    md.append("\n## 3. Protocol Discrepancy Sensitivity (Frozen `J11_M3_STC_Core`)\n")
    md.append("| Cohort | Coded vs Corrected | WB Gain (Coded -> Corr) | Tgt Gain (Coded -> Corr) | Cos WB (Coded -> Corr) | ALFF Gain (Coded -> Corr) |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for cid, d in sens["ds001927_30m_vs_20m"]["J11_M3_STC_Core"].items():
        md.append(
            f"| `{cid}` | 30m -> 20m | {d['coded_wb_mse_pct_gain']:+.3f}% -> {d['corrected_wb_mse_pct_gain']:+.3f}% ({d['delta_wb_mse_pct_gain']:+.3f}%) "
            f"| {d['coded_tgt_mse_pct_gain']:+.3f}% -> {d['corrected_tgt_mse_pct_gain']:+.3f}% ({d['delta_tgt_mse_pct_gain']:+.3f}%) "
            f"| {d['coded_cos_wb']:+.4f} -> {d['corrected_cos_wb']:+.4f} | {d['coded_alff_mse_pct_gain']:+.2f}% -> {d['corrected_alff_mse_pct_gain']:+.2f}% |"
        )
    ds = sens["ds000201_24h_vs_3h"]["J11_M3_STC_Core"]
    md.append(
        f"| `ds000201_sleep_deprivation` | 24h -> 3h | {ds['coded_wb_mse_pct_gain']:+.2f}% -> {ds['corrected_wb_mse_pct_gain']:+.2f}% ({ds['delta_wb_mse_pct_gain']:+.2f}%) "
        f"| {ds['coded_tgt_mse_pct_gain']:+.2f}% -> {ds['corrected_tgt_mse_pct_gain']:+.2f}% | {ds['coded_cos_wb']:+.4f} -> {ds['corrected_cos_wb']:+.4f} "
        f"| {ds['coded_alff_mse_pct_gain']:+.2f}% -> {ds['corrected_alff_mse_pct_gain']:+.2f}% ({ds['delta_alff_mse_pct_gain']:+.2f}%) |"
    )
    md.append("\n## 4. Table 10 11-Fold LOIO Exact Reconciliation\n")
    for mk, mv in tab10["loio_joint11_11fold"].items():
        md.append(
            f"- **{mk}**: WB `{mv['wb_mse_pass']}/11` (median `{mv['median_wb_mse_pct_gain']:+.2f}%`), "
            f"Tgt `{mv['tgt_mse_pass']}/11` (median `{mv['median_tgt_mse_pct_gain']:+.2f}%`), "
            f"Redistr `{mv['redistr_pass']}/11`, Pos WB Cos `{mv['pos_cos_wb']}/11` (median `{mv['median_cos_wb']:+.4f}`), "
            f"Union(WB|Tgt|Red) `{mv['union_wb_or_tgt_or_redistr']}/11`"
        )
    (out_dir / "provenance_and_drives.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[Audit 1] Saved provenance_and_drives.json & .md cleanly!", flush=True)


if __name__ == "__main__":
    main()
