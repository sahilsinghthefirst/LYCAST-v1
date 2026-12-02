from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent


def _load(rel: str | Path) -> dict[str, Any]:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def _tex(text: Any) -> str:
    s = str(text)
    repls = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for a, b in repls:
        s = s.replace(a, b)
    return s


def _img(rel: str) -> str:
    p = (REPO_ROOT / rel).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Missing figure required for monograph: {p}")
    return str(p).replace("\\", "/")


def _sci(x: float, digits: int = 2) -> str:
    s = f"{float(x):.{digits}e}"
    mant, exp = s.split("e")
    return rf"{mant} \times 10^{{{int(exp)}}}"


def _pfmt(p: float) -> str:
    return "$<0.0001$" if p < 0.0001 else f"{p:.4f}"


def _build_latex_source() -> str:
    v4_e2 = _load("results/v4/e2/v4_e2_adapters_report.json")
    v4_e4 = _load("results/v4/e4/v4_e4_joint_inversion_report.json")
    v5_e4 = _load("results/v5/e4/v5_e4_joint_inversion_report.json")
    v6_e2 = _load("results/v6/e2/v6_e2_adapters_report.json")
    v6_e4 = _load("results/v6/e4/v6_e4_joint7_inversion_report.json")
    v7_e2 = _load("results/v7/e2/v7_e2_adapters_report.json")
    v7_e3 = _load("results/v7/e3/v7_e3_joint7_unified_report.json")
    v7_e5 = _load("results/v7/e5/v7_e5_external_validation_report.json")

    e0 = _load("results/v8/e0/v8_e0_audit_report.json")
    e05 = _load("results/v8/e05/v8_e05_nondegeneracy_report.json")
    e1 = _load("results/v8/e1/v8_e1_benchmark_report.json")
    e2 = _load("results/v8/e2/v8_e2_adapters_report.json")
    e3 = _load("results/v8/e3/v8_e3_joint_inversion_report.json")
    e4 = _load("results/v8/e4/v8_e4_loio_controls_report.json")
    e5 = _load("results/v8/e5/v8_e5_untouched_external_validation_report.json")
    sa = _load("results/benchmarks/suite_a_vbt_baselines.json")
    pr = _load("results/benchmarks/parcellation_robustness.json")
    man_orig = _load("results/v8/freeze_manifest_v8.json")
    man_clean = _load("results/v8/freeze_manifest_v8_clean.json")

    a1 = _load("results/v8_audit/provenance_and_drives.json")
    a2 = _load("results/v8_audit/suite_a_stronger_opponents.json")
    a3 = _load("results/v8_audit/power_and_sham_did.json")
    a4 = _load("results/v8_audit/permutation_null_and_ebic.json")
    a5 = _load("results/v8_audit/baseline_swap_personalization.json")

    n_ad_v4 = (
        len(v4_e2["ds002766"]["subjects"])
        + len(v4_e2["ds007022"]["arm_group_heldout"])
        + len(v4_e2["scidata2025"]["arm_group_heldout"])
    )
    n_ad_v6 = n_ad_v4 + len(v6_e2["ds006693"]["arm_group_heldout"]) + len(v6_e2["ds005598"]["arm_group_heldout"])
    n_ad_v7 = n_ad_v6 + int(v7_e2["gates_summary"]["n_arms_pass"].split("/")[0])
    n_ad_v8 = n_ad_v7 + int(e2["gates_summary"]["n_arms_pass"].split("/")[0])

    v8_new_scans = sum(
        _load(f"data/v8_parcellated/{ds}/ingest_qc_manifest.json")["total_scans"]
        for ds in ("ds003037", "ds001408", "ds004021")
    )
    v8_total_scans = 1359 + int(v8_new_scans)
    v8_qc_subs = sum(int(r["qc_passed_subjects"]) for r in a1["provenance_12_cohorts"])
    v8_proc_subs = sum(int(r["bids_enrolled_or_processed"]) for r in a1["provenance_12_cohorts"])

    j7 = e3["joint7_nested_inversion"]
    j11 = e3["joint11_nested_inversion"]
    d7 = e3["diagnostic1_direct_uniform_joint7"]
    d11 = e3["diagnostic1_direct_uniform_joint11"]
    eb7 = a4["exact_ebic_comparison_tables8_9"]["joint7_nested_inversion"]
    eb11 = a4["exact_ebic_comparison_tables8_9"]["joint11_nested_inversion"]
    p7 = a4["joint7_permutation_null"]
    p11 = a4["joint11_permutation_null"]

    s25_a2 = a2["summary_25_arms"]
    fp_a2 = a2["fingerprinting_summary"]
    fp_coh_a2 = a2["fingerprinting_cohorts"]
    sid = sa["subject_identifiability"]["summary_across_cohorts"]
    sid_cohs = sa["subject_identifiability"]["cohorts"]

    tri = e5["untouched_external_triad"]
    tri_s = e5["summary"]["v8_J11_M5_triad"]
    madrs = e5["behavioral_and_clinical_linkage"]["ds008064_madrs_clinical_zeroshot"]
    ds5598_rew = e5["behavioral_and_clinical_linkage"]["ds005598_motor_learning_oos"]["paradigms"]["ds005598_reward_motor"]
    ds5598_rot = e5["behavioral_and_clinical_linkage"]["ds005598_motor_learning_oos"]["paradigms"]["ds005598_visuomotor_rot"]
    sb = e4["ds000201_global_sleep_boundary"]["eval_J11_M5_zeroshot"]
    sb_alff_gain = 100.0 * (sb["alff_mse_frozen"] - sb["alff_mse_pred"]) / max(sb["alff_mse_frozen"], 1e-12)
    sb_sens = a1["protocol_sensitivity_check"]["ds000201_24h_vs_3h"]["J11_M3_STC_Core"]

    rec_j7_win = a1["table10_loio_reconciliation"]["loio_joint7_7fold"]["eval_winner_ebic"]
    rec_j11_win = a1["table10_loio_reconciliation"]["loio_joint11_11fold"]["eval_winner_ebic"]
    rec_j11_m4 = a1["table10_loio_reconciliation"]["loio_joint11_11fold"]["eval_M4_Unified_Sym"]
    rec_j11_m5 = a1["table10_loio_reconciliation"]["loio_joint11_11fold"]["eval_M5_Unified_Directed"]

    m_order = [
        "M0_Null",
        "M1_Gain_Only",
        "M2_Fast_Tag",
        "M3_STC_Core",
        "M4_Unified_Sym_STC",
        "M5_Unified_Directed_STC",
    ]

    def _e3_rows(jobj: dict[str, Any], ebobj: dict[str, Any]) -> str:
        out = []
        win = jobj["winner_ebic"]
        for m in m_order:
            r = jobj["models"][m]
            em = ebobj["models"][m]
            p = r["params"]
            lbl = rf"\textbf{{\texttt{{{_tex(m)}}}}}" if m == win else rf"\texttt{{{_tex(m)}}}"
            out.append(
                f"{lbl} & {r['k']} & {p['eta']:.3f} & {p['alpha']:.3f} & {p['beta']:.3f} & {p['gamma']:.3f} & {p['rho']:.3f} "
                f"& {r['delta_chi2_vs_null']:+.2f} & {r['delta_bic_vs_null']:+.2f} "
                f"& {em['delta_ebic_coded']:+.2f} & {em['delta_ebic_chen_chen_2008']:+.2f} & {r['r2_projected']:.3f} \\\\"
            )
        return "\n".join(out)

    our_sa = s25_a2["two_timescale_cayley_smith_mou"]
    mindy_sa = s25_a2["mindy"]
    mou_sa = s25_a2["mou_ec_diag_q"]
    var1_sa = s25_a2["var1_diag_q"]
    var1f_sa = s25_a2["var1_full_noise_q"]
    emp_sa = s25_a2["empirical_cov_carryforward"]
    lw_sa = s25_a2["ledoit_wolf_cov_carryforward"]

    homo_ratio_min = mindy_sa["homotopic_mae"]["mean"] / our_sa["homotopic_mae"]["mean"]
    homo_ratio_max = var1_sa["homotopic_mae"]["mean"] / our_sa["homotopic_mae"]["mean"]
    homo_ratio_mou = mou_sa["homotopic_mae"]["mean"] / our_sa["homotopic_mae"]["mean"]
    mindy_speedup = mindy_sa["fit_sec"]["mean"] / our_sa["fit_sec"]["mean"]

    total_fp_n = sum(fp_coh_a2[ck]["n_subjects"] for ck in ("MSC_patch3", "ds005598", "ds004021"))
    pr_cast = pr["cohorts"]["ds002766_cast"]["zeroshot_100"]
    pr_aofc = pr["cohorts"]["ds006693_aOFC_cTBS"]["zeroshot_100"]

    prov_rows = []
    for r in a1["provenance_12_cohorts"]:
        reg_short = (
            r["source_space_registration"]
            .replace("Upstream CIFTI-2 fs_LR32k derivatives (.dtseries.nii) mapped via Schaefer-200 .dlabel.nii", "CIFTI-2 fs\\_LR32k $\\to$ Sch200")
            .replace("Upstream CIFTI-2 fs_LR32k derivatives mapped via Schaefer-200 .dlabel.nii", "CIFTI-2 fs\\_LR32k $\\to$ Sch200")
            .replace("fMRIPrep derivative space-MNI152NLin2009cAsym_desc-preproc_bold (direct affine lookup)", "fMRIPrep MNI152NLin2009cAsym")
            .replace("Native EPI -> MNI152 EPI template (12-DOF affine on baseline; 6-DOF rigid post->baseline); ", "Native 12-DOF/6-DOF MNI (")
            .replace("Native 2-echo EPI (TE=14.6, 39.04 ms) T2*-optimal combination; 12-DOF baseline->MNI (echo-2) + 6-DOF rigid within-subject; ", "2-echo T2* 12-DOF/6-DOF (")
            .replace("Native EPI N4-lite bias-flattened 12-DOF affine baseline->MNI + 6-DOF rigid within-subject; ", "Native N4 12-DOF/6-DOF (")
            .replace("Native EPI N4-lite 12-DOF affine baseline->MNI + 6-DOF rigid post->baseline; ", "Native N4 12-DOF/6-DOF (")
            .replace("Native EPI N4-lite 12-DOF affine baseline->MNI + 6-DOF rigid within-subject; ", "Native N4 12-DOF/6-DOF (")
        )
        if "(" in reg_short and not reg_short.endswith(")"):
            reg_short += ")"
        filt_short = (
            r["filtering_confounds"]
            .replace("Upstream precision-fMRI denoised CIFTI; parcel mean extraction", "Upstream denoised CIFTI")
            .replace("6 motion + WM + CSF + fMRIPrep DCT cosine high-pass (0.008 Hz); no extra low-pass", "6 mot+WM+CSF+0.008 Hz HP")
            .replace("Top-5 interior WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz 4th-order zero-phase Butterworth", "5-aCompCor+detr+0.01--0.10 Hz")
            .replace("Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth", "5-aCompCor+detr+0.01--0.10 Hz")
        )
        mot_short = (
            r["motion_qc_threshold"]
            .replace("Upstream binary frame tmask (FD <= 0.2 mm in Newbold 2020)", "FD $\\le 0.2$ mm tmask")
            .replace("Upstream binary frame tmask (FD <= 0.2 mm); Patch-3 excludes sub-MSC02 & sub-MSC06", "FD $\\le 0.2$ mm; Patch-3")
            .replace("Framewise FD <= 0.50 mm (drop initial 4 frames; fallback if <35% kept); raw file >= 100 MB", "FD $\\le 0.50$ mm; cap 10/arm")
            .replace("DVARS MAD z > 3.5 spike scrubbing (drop initial frames); min MNI NCC=0.8366", "DVARS $z>3.5$; NCC$\\ge 0.84$")
            .replace("DVARS MAD z > 3.5 spike scrub (drop 5 initial); MNI NCC >= 0.72, empty parcels <= 5", "DVARS $z>3.5$; NCC$\\ge 0.72$")
            .replace("6-DOF mean FD <= 0.50 mm + DVARS MAD z > 3.5 scrub + MNI NCC >= 0.78 + empty <= 5 + kept >= 60", "FD$\\le 0.50$+DVARS; NCC$\\ge 0.78$")
        )
        prov_rows.append(
            f"\\texttt{{{_tex(r['cohort'])}}} & \\texttt{{\\tiny {_tex(r['doi'])}}} & {r['bids_enrolled_or_processed']}/{r['qc_passed_subjects']} "
            f"& {reg_short} & {filt_short} & {mot_short} \\\\"
        )
    prov_rows_tex = "\n".join(prov_rows)

    drive_rows = []
    for r in a1["drive_parameters"]["rows"]:
        ns = len(r["stim_parcel_ids"]) if isinstance(r["stim_parcel_ids"], list) else 200
        nc = len(r["readout_circuit_parcel_ids"]) if isinstance(r["readout_circuit_parcel_ids"], list) else 200
        cid_short = r["cohort_id"].replace(" (+sham/xov)", "").replace(" (+sham)", "")
        phys_s = (
            r["stim_physics"]
            .replace(" (behavioral disuse)", "")
            .replace(" (behavioral skill)", "")
            .replace(" (behavioral motor)", "")
            .replace(" (global uniform)", "")
            .replace(" (continuous global)", " (global)")
            .replace("linresp (focal rTMS); direct on Control 2", "linresp (rTMS)")
            .replace("linresp (focal cTBS)", "linresp (cTBS)")
            .replace("linresp (focal rTMS)", "linresp (rTMS)")
            .replace("linresp (focal 1 Hz rTMS)", "linresp (1Hz)")
            .replace("linresp (focal 5 Hz rTMS)", "linresp (5Hz)")
            .replace("linresp (focal ILF EEG NF)", "linresp (NF)")
        )
        dur_s = (
            r["duration"]
            .replace(" (ses-0..ses-4; eval ses-2,3,4 = 42,91,182 d) + 75 d follow-up", "")
            .replace(" (of 14 d) + 10 d post-cast recovery", " (+10d rec)")
            .replace("Coded: 30 min active + 10 min post-rest (Published protocol: 20 min)", "30m+10m (20m pub)")
            .replace("Coded: 24 h (1.0 d) continuous (Published protocol: 3 h partial sleep restriction)", "24h cont. (3h pub)")
            .replace("2-day 6-run: 45m adapt + 30m wash + 22.5h overnight + 45m adapt + 30m wash", "2d: 2x(45m+30m)")
            .replace("42 d (6 weeks) daily pulsed", "42d daily pulsed")
            .replace("14 d (2 weeks) daily pulsed", "14d daily pulsed")
            .replace(" active + ", "+")
            .replace(" post-rest", " rest")
            .replace(" min", "m")
        )
        duty_raw = r["duty_cycle"]
        if "24/7" in duty_raw or "1.000" in duty_raw:
            duty_s = "1.00"
        elif "0.0417" in duty_raw:
            duty_s = "1h/24h"
        elif "0.03125" in duty_raw:
            duty_s = "45m/24h"
        elif "0.0208" in duty_raw:
            duty_s = "30m/24h"
        elif "Two 45 min" in duty_raw:
            duty_s = "2x45m/24h"
        elif "30m coded" in duty_raw:
            duty_s = "30m (20m)"
        else:
            duty_s = duty_raw.split("(")[-1].rstrip(")").replace(" on / ", "/").replace(" rest", "")
        if "DISCREPANCY" in r["amplitude_note"] or r["cohort_id"] == "scidata2025_rtms":
            flag = r"\textbf{Code$\ne$Dict}"
        elif "Published protocol:" in r["duration"]:
            flag = r"\textbf{Dur.\ err.}"
        elif r["role"].startswith("Untouched"):
            flag = "External"
        else:
            flag = "OK"
        drive_rows.append(
            f"\\texttt{{{_tex(cid_short)}}} & {_tex(phys_s)} & {r['amplitude_coded']:+.2f} "
            f"& {_tex(dur_s)} & {_tex(duty_s)} & {ns}/{nc} & {flag} \\\\"
        )
    drive_rows_tex = "\n".join(drive_rows)

    sens_rows = []
    for cid, d in a1["protocol_sensitivity_check"]["ds001927_30m_vs_20m"]["J11_M3_STC_Core"].items():
        sens_rows.append(
            f"\\texttt{{{_tex(cid)}}} & 30m $\\to$ 20m "
            f"& {d['coded_wb_mse_pct_gain']:+.2f}\\% $\\to$ {d['corrected_wb_mse_pct_gain']:+.2f}\\% "
            f"& {d['coded_tgt_mse_pct_gain']:+.2f}\\% $\\to$ {d['corrected_tgt_mse_pct_gain']:+.2f}\\% "
            f"& {d['coded_cos_wb']:+.3f} $\\to$ {d['corrected_cos_wb']:+.3f} "
            f"& {d['coded_alff_mse_pct_gain']:+.2f}\\% $\\to$ {d['corrected_alff_mse_pct_gain']:+.2f}\\% \\\\"
        )
    sens_rows.append(
        f"\\texttt{{ds000201\\_sleep\\_deprivation}} & 24h $\\to$ 3h "
        f"& {sb_sens['coded_wb_mse_pct_gain']:+.1f}\\% $\\to$ {sb_sens['corrected_wb_mse_pct_gain']:+.1f}\\% "
        f"& {sb_sens['coded_tgt_mse_pct_gain']:+.1f}\\% $\\to$ {sb_sens['corrected_tgt_mse_pct_gain']:+.1f}\\% "
        f"& {sb_sens['coded_cos_wb']:+.3f} $\\to$ {sb_sens['corrected_cos_wb']:+.3f} "
        f"& {sb_sens['coded_alff_mse_pct_gain']:+.1f}\\% $\\to$ {sb_sens['corrected_alff_mse_pct_gain']:+.1f}\\% \\\\"
    )
    sens_rows_tex = "\n".join(sens_rows)

    m7_order = [
        ("empirical_cov_carryforward", r"Empirical $\Sigma_{\mathrm{train}}$ Carry-Fwd"),
        ("ledoit_wolf_cov_carryforward", r"Ledoit--Wolf Shrinkage Carry-Fwd \cite{Ledoit2004}"),
        ("var1_diag_q", r"Discrete VAR(1) / Diag-$Q$ (V3)"),
        ("var1_full_noise_q", r"Full-Noise Discrete VAR(1) (Full $Q$)"),
        ("mou_ec_diag_q", r"MOU-EC Diag-$\Sigma_{\mathrm{in}}$ \cite{Gilson2016}"),
        ("mindy", r"MINDy Tanh-ODE \cite{Singh2020}"),
        ("two_timescale_cayley_smith_mou", r"\textbf{Two-Timescale MOU (Ours)}"),
    ]
    suite_a7_rows = []
    for mk, mlbl in m7_order:
        d = s25_a2[mk]
        f = fp_a2[mk]
        dc = f"{'Y' if d['is_dynamical_generative'] else 'N'}/{'Y' if d['is_continuous_time'] else 'N'}"
        lag_s = f"{d['heldout_fc_lag_r']['mean']:.4f}" if d["heldout_fc_lag_r"] else "---"
        asy_s = f"{d['heldout_fc_lag_asym_r']['mean']:.4f}" if d["heldout_fc_lag_asym_r"] else "---"
        id_s = f"{100*f['macro_id_acc_params']:.1f}\\%"
        if "macro_id_acc_joint" in f:
            id_s += rf" / \textbf{{{100*f['macro_id_acc_joint']:.1f}\%}}"
        pr_s = rf"\textbf{{{d['n_arms_pass_static_gate']}}}" if d["n_arms_pass_static_gate"] == "25/25" else d["n_arms_pass_static_gate"]
        suite_a7_rows.append(
            f"{mlbl} & {dc} & {d['heldout_fc0_r']['mean']:.4f} & {d['homotopic_mae']['mean']:.4f} "
            f"& {lag_s} & {asy_s} & {d['psd_clip_energy_frac']['mean']:.4f} & {pr_s} & {id_s} \\\\"
        )
    suite_a7_rows_tex = "\n".join(suite_a7_rows)

    fp7_rows = []
    for ck, cname in [
        ("MSC_patch3", r"MSC Patch-3 ($n=8$, $\mathrm{TR}=2.2$\,s)"),
        ("ds005598", r"\texttt{ds005598} ($n=36$, $\mathrm{TR}=2.0$\,s)"),
        ("ds004021", r"\texttt{ds004021} ($n=32$, $\mathrm{TR}=2.0$\,s)"),
    ]:
        cm = fp_coh_a2[ck]["models"]
        fp7_rows.append(
            f"{cname} & {100*cm['empirical_cov_carryforward']['id_acc_params']:.1f}\\% "
            f"& {100*cm['var1_full_noise_q']['id_acc_params']:.1f}\\% "
            f"& {100*cm['var1_full_noise_q']['id_acc_joint']:.1f}\\% "
            f"& {100*cm['mindy']['id_acc_params']:.1f}\\% "
            f"& {100*cm['two_timescale_cayley_smith_mou']['id_acc_params']:.1f}\\% "
            f"& \\textbf{{{100*cm['two_timescale_cayley_smith_mou']['id_acc_joint']:.1f}\\%}} \\\\"
        )
    fp7_rows.append(
        rf"\midrule \textbf{{Macro Mean (3 Cohorts, $n={total_fp_n}$)}} "
        f"& {100*fp_a2['empirical_cov_carryforward']['macro_id_acc_params']:.1f}\\% "
        f"& {100*fp_a2['var1_full_noise_q']['macro_id_acc_params']:.1f}\\% "
        f"& {100*fp_a2['var1_full_noise_q']['macro_id_acc_joint']:.1f}\\% "
        f"& {100*fp_a2['mindy']['macro_id_acc_params']:.1f}\\% "
        f"& {100*fp_a2['two_timescale_cayley_smith_mou']['macro_id_acc_params']:.1f}\\% "
        rf"& \textbf{{{100*fp_a2['two_timescale_cayley_smith_mou']['macro_id_acc_joint']:.1f}\%}} \\"
    )
    fp7_rows_tex = "\n".join(fp7_rows)

    e2_rows = []
    for k, d in e2["arms"].items():
        role_s = "Control / Sham" if d.get("is_control_arm") else "Active"
        e2_rows.append(
            f"\\texttt{{{_tex(k)}}} & {role_s} & {d['n_subjects']} & {d['tr_sec']:.2f}\\,s "
            f"& {d['heldout_whole_brain_fc0_r']:.4f} & {d['heldout_homotopic_mean_abs_err']:.4f} "
            f"& {d['psd_clip_energy_frac']:.4f} & {d['max_real_eig_J0']:.4f} & \\textbf{{PASS}} \\\\"
        )
    e2_rows_tex = "\n".join(e2_rows)

    perm_rows = []
    for slbl, pr_d in (("Joint-7 (LinResp)", p7), ("Joint-11 (LinResp)", p11)):
        nd = pr_d["M3_null_distribution"]
        oc = pr_d["unpermuted_observed_check"]
        tc = pr_d["top10_exact_ode_certification"]
        perm_rows.append(
            f"\\textbf{{{slbl}}} & {pr_d['n_unique_subject_clusters']}/{pr_d['n_cohort_subject_rows']} "
            f"& \\textbf{{{oc['locked_v8_e3_M3_dchi2']:.2f}}} & {nd['mean']:.2f} "
            f"& {nd['q95']:.2f} ({nd['exact_grid_q95']:.2f}) & {nd['q99']:.2f} ({nd['exact_grid_q99']:.2f}) "
            f"& {nd['max']:.2f} ({tc['exact_ode_max_null_dchi2']:.2f}) "
            f"& \\textbf{{{nd['empirical_p_value']:.4f}}} \\\\"
        )
    perm_rows_tex = "\n".join(perm_rows)

    loio_rows = []
    for cid, fv in e4["loio_joint11_11fold"].items():
        em = fv["eval_M5_Unified_Directed"]
        e4m = fv["eval_M4_Unified_Sym"]
        wb_st = r"\textbf{PASS}" if em["wb_beats_frozen"] else "MISS"
        tg_st = r"\textbf{PASS}" if em["tgt_beats_frozen"] else "MISS"
        tg4_st = r"\textbf{PASS}" if e4m["tgt_beats_frozen"] else "MISS"
        rd_st = r"\textbf{PASS}" if em["redistr_beats_frozen"] else "MISS"
        loio_rows.append(
            f"\\texttt{{{_tex(cid)}}} & \\texttt{{{_tex(fv['fold_winner_ebic'].split('_')[0])}}} "
            f"& {em['wb_mse_pct_gain']:+.2f}\\% ({wb_st}) & {em['tgt_mse_pct_gain']:+.2f}\\% ({tg_st}) "
            f"& {e4m['tgt_mse_pct_gain']:+.2f}\\% ({tg4_st}) & {rd_st} & {em['cos_sim_wb']:+.3f} \\\\"
        )
    loio_rows_tex = "\n".join(loio_rows)

    ctrl_rows = []
    ctrl_pretty = {
        "control1_ds007022_control_arm": r"\texttt{ds007022} Control Arm (26w no-training)",
        "control2_scidata2025_motor_control": r"SciData 2025 Motor Control (no rTMS)",
        "control3_ds006693_double_blind_sham_ctbs": r"\texttt{ds006693} Double-Blind Sham cTBS",
        "control4_msc_patch3_stationary": r"\texttt{ds000224} MSC Patch-3 Stationary",
        "control5_ds003037_double_blind_sham_rtms": r"\texttt{ds003037} Double-Blind Sham rTMS",
        "control6_ds001408_double_blind_sham_nf": r"\texttt{ds001408} Double-Blind Sham NF",
    }
    for ck, cv in e4["sanity_and_sham_controls_6"].items():
        fa_s = r"\textbf{NO (0 FA)}" if not cv["ebic_synaptic_false_alarm"] else "YES"
        if "inversion" in cv:
            inv = cv["inversion"]
            ctrl_rows.append(
                f"{ctrl_pretty.get(ck, _tex(ck))} & {cv['n_subjects']} & \\texttt{{{_tex(inv['winner_ebic'])}}} "
                f"& \\texttt{{{_tex(inv['winner_bic'])}}} & {inv['models']['M1_Gain_Only']['delta_chi2_vs_null']:+.2f} "
                f"& {inv['models']['M5_Unified_Directed_STC']['delta_chi2_vs_null']:+.2f} & {fa_s} \\\\"
            )
        else:
            n_clean = sum(1 for r in cv["per_subject"] if not r["false_alarm"])
            ctrl_rows.append(
                f"{ctrl_pretty.get(ck, _tex(ck))} & {cv['n_subjects']} & {n_clean}/{cv['n_subjects']} stationary "
                f"& --- & --- & --- & {fa_s} \\\\"
            )
    ctrl_rows_tex = "\n".join(ctrl_rows)

    e5_rows = []
    e5_keys = [
        ("ds003037_active_rtms", r"\texttt{ds003037} Active 5\,Hz rTMS (2w)"),
        ("ds003037_sham_to_active_crossover", r"\texttt{ds003037} Crossover Active (2w)"),
        ("ds003037_sham_rtms_specificity", r"\texttt{ds003037} Sham Specificity"),
        ("ds001408_active_nf", r"\texttt{ds001408} Active ILF NF (30m)"),
        ("ds001408_sham_nf_specificity", r"\texttt{ds001408} Sham Specificity"),
        ("ds004021_visuomotor_adapt_primary", r"\texttt{ds004021} Visuomotor Adapt (D1/D2)"),
        ("ds004021_visuomotor_washout_overnight", r"\texttt{ds004021} Washout / Overnight"),
    ]
    for ek, elbl in e5_keys:
        b = tri[ek]
        m8, m7, m6 = b["v8_J11_M5_zeroshot"], b["v7_single_rate_closed_loop_M4"], b["v6_openloop_bcm_send"]
        wb_st = r"\textbf{PASS}" if m8["wb_beats_frozen"] else "MISS"
        rd_st = r"\textbf{PASS}" if m8["redistr_beats_frozen"] else "MISS"
        al_st = r"\textbf{PASS}" if m8["alff_beats_frozen"] else "MISS"
        e5_rows.append(
            f"{elbl} & {m8['n_subjects']} & {m8['wb_mse_pct_gain']:+.2f}\\% ({wb_st}) "
            f"& {m8['tgt_mse_pct_gain']:+.2f}\\% & {rd_st} & {al_st} & {m8['cos_sim_wb']:+.3f} "
            f"& {m7['tgt_mse_pct_gain']:+.2f}\\% & {m6['tgt_mse_pct_gain']:+.2f}\\% \\\\"
        )
    e5_rows_tex = "\n".join(e5_rows)

    pr_rows = []
    for ck, cv in pr["cohorts"].items():
        b = cv["baseline_100"]
        if "zeroshot_100" in cv:
            z = cv["zeroshot_100"]
            zs = f"Tgt {z['tgt_mse_pct_gain']:+.2f}\\%, WB {z['wb_mse_pct_gain']:+.2f}\\%, cos {z['cos_sim_wb']:+.3f}, signMatch={z['tgt_sign_match']}"
        else:
            zs = f"EBIC winner \\texttt{{{_tex(cv['winner_ebic_100'])}}} ($M_5\\,\\Delta\\chi^2={cv['M5_delta_chi2_100']:+.2f}$, 0 FA)"
        pr_rows.append(
            f"\\texttt{{{_tex(ck)}}} & {b['heldout_fc0_r']:.4f} & {b['heldout_homotopic_mae']:.4f} "
            f"& {b['psd_clip_energy_frac']:.4f} & {zs} \\\\"
        )
    pr_rows_tex = "\n".join(pr_rows)

    a3_pow_rows = []
    for cid, v in a3["single_arm_power_11_active"].items():
        wcod = v["winner_ebic_coded"].split("_")[0]
        wcc = v["winner_ebic_chen_chen"].split("_")[0]
        a3_pow_rows.append(
            f"\\texttt{{{_tex(cid)}}} & {v['n_subjects']} & {v['projected_noise_var']:.1f} "
            f"& {v['M1_delta_chi2']:+.2f} & {v['M3_delta_chi2']:+.2f} & {v['M5_delta_chi2']:+.2f} "
            f"& {v['M3_delta_bic']:+.2f} & {v['M3_delta_ebic_coded']:+.2f} / {v['M3_delta_ebic_chen_chen']:+.2f} "
            f"& \\texttt{{{wcod}}} / \\texttt{{{wcc}}} \\\\"
        )
    a3_pow_rows_tex = "\n".join(a3_pow_rows)

    did_pretty = {
        "ds006693_aOFC_vs_arm_sham": r"\texttt{ds006693} aOFC vs.\ Sham (x-over)",
        "ds006693_pOFC_vs_arm_sham": r"\texttt{ds006693} pOFC vs.\ Sham (x-over)",
        "ds003037_active_vs_sham_rtms": r"\texttt{ds003037} rTMS vs.\ Sham (parallel)",
        "ds001408_active_vs_sham_nf": r"\texttt{ds001408} ILF NF vs.\ Sham (parallel)",
    }
    a3_did_rows = []
    for lbl, v in a3["active_minus_sham_did"].items():
        d = v["did_active_minus_sham"]
        aa = v["active_alone_wb_decomp"]
        ss = v["sham_alone_wb_decomp"]
        a3_did_rows.append(
            f"{did_pretty.get(lbl, _tex(lbl))} & {v['n_active']}/{v['n_sham']} "
            f"& {d['wb_mse_pct_gain']:+.2f}\\% & {d['tgt_mse_pct_gain']:+.2f}\\% & {d['cos_wb']:+.3f} "
            f"& {aa['mse_pct_gain']:+.2f}\\% / {ss['mse_pct_gain']:+.2f}\\% "
            f"& {ss['rtm_share_of_alignment_pct']:.1f}\\% "
            f"& {aa['residual_specific_cos']:+.3f} / {ss['residual_specific_cos']:+.3f} \\\\"
        )
    a3_did_rows_tex = "\n".join(a3_did_rows)

    a5_rows = []
    for ak, v in a5["per_arm"].items():
        w, wg = v["wb_mse_own_vs_swapped"], v["wb_mse_own_vs_group"]
        t = v["tgt_mse_own_vs_swapped"]
        c, cg = v["cos_wb_own_vs_swapped"], v["cos_wb_own_vs_group"]
        a5_rows.append(
            f"\\texttt{{{_tex(ak)}}} & {v['n_subjects']} "
            f"& {w['mean_diff_own_minus_ref']:+.1e} ({_pfmt(w['perm_p_10k'])}) "
            f"& {t['mean_diff_own_minus_ref']:+.1e} ({_pfmt(t['perm_p_10k'])}) "
            f"& {c['mean_own']:+.3f}/{c['mean_ref']:+.3f}/{cg['mean_ref']:+.3f} "
            f"& {100*w['own_better_frac']:.1f}\\% & {_pfmt(c['perm_p_10k'])} \\\\"
        )
    p5 = a5["pooled_across_8_active_arms"]
    a5_rows.append(
        rf"\midrule \textbf{{POOLED (8 Arms)}} & \textbf{{{p5['n_subject_arm_observations']}}} "
        f"& {p5['wb_mse_own_vs_swapped']['mean_diff_own_minus_ref']:+.1e} ({_pfmt(p5['wb_mse_own_vs_swapped']['wilcoxon_p'])}) "
        f"& {p5['tgt_mse_own_vs_swapped']['mean_diff_own_minus_ref']:+.1e} ({_pfmt(p5['tgt_mse_own_vs_swapped']['wilcoxon_p'])}) "
        f"& {p5['cos_wb_own_vs_swapped']['mean_own']:+.3f}/{p5['cos_wb_own_vs_swapped']['mean_ref']:+.3f}/{p5['cos_wb_own_vs_group']['mean_ref']:+.3f} "
        f"& {100*p5['wb_mse_own_vs_swapped']['own_better_frac']:.1f}\\% & {_pfmt(p5['cos_wb_own_vs_swapped']['wilcoxon_p'])} \\\\"
    )
    a5_rows_tex = "\n".join(a5_rows)

    sha_rows = "\n".join(
        f"\\texttt{{{_tex(fp)}}} & \\texttt{{\\footnotesize {digest}}} \\\\"
        for fp, digest in man_clean["locked_file_sha256"].items()
    )

    hm = e05["check1_multiscale_responsiveness"]["target_abs_dFC0_by_horizon"]
    c2 = e05["check2_pulsed_resting_alff_hygiene"]
    c3 = e05["check3_26w_adaptation_and_redistribution"]
    c5 = e05["check5_linear_response_and_jacobian"]
    jac5_cond = c5["m5_5param_jacobian_cond"]
    jac5_rank = c5["m5_5param_jacobian_rank"]

    tex = rf"""\documentclass[10pt,letterpaper]{{article}}

\usepackage[margin=0.78in,top=0.85in,bottom=0.85in]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs,longtable,tabularx,array}}
\usepackage{{graphicx}}
\usepackage[dvipsnames]{{xcolor}}
\usepackage{{tcolorbox}}
\usepackage{{microtype}}
\usepackage[font=small,labelfont=bf,skip=6pt]{{caption}}
\usepackage{{float}}
\usepackage{{listings}}
\usepackage[colorlinks=true,linkcolor=NavyBlue,citecolor=TealBlue,urlcolor=NavyBlue,bookmarks=true,bookmarksopen=true]{{hyperref}}

% Brand palette
\definecolor{{DeepNavy}}{{HTML}}{{0F2942}}
\definecolor{{AccentBlue}}{{HTML}}{{1D4ED8}}
\definecolor{{AccentTeal}}{{HTML}}{{0F766E}}
\definecolor{{AccentAmber}}{{HTML}}{{B45309}}
\definecolor{{AccentRed}}{{HTML}}{{B91C1C}}
\definecolor{{SoftBg}}{{HTML}}{{F8FAFC}}
\definecolor{{CalloutBg}}{{HTML}}{{EFF6FF}}
\definecolor{{WarnBg}}{{HTML}}{{FFFBEB}}
\definecolor{{GreenBg}}{{HTML}}{{ECFDF5}}
\definecolor{{RuleGray}}{{HTML}}{{CBD5E1}}

% Clean native running header & footer without fancyhdr
\makeatletter
\def\ps@monograph{{%
  \def\@oddhead{{\footnotesize\sffamily\color{{gray}}Brain Rewire (Version 8, Rev 2) --- Peer-Review Audited Technical Monograph \hfill Continuous-Time MOU Bridge \& Two-Timescale Cascade}}%
  \def\@oddfoot{{\footnotesize\sffamily\color{{gray}}Release \texttt{{v8.0-clean}} (0.0 ULP + Read-Only Peer-Review Audited) \hfill Page \thepage}}%
  \let\@evenhead\@oddhead%
  \let\@evenfoot\@oddfoot%
}}
\renewcommand\section{{\@startsection{{section}}{{1}}{{\z@}}%
  {{-2.8ex \@plus -0.8ex \@minus -.2ex}}%
  {{1.2ex \@plus .2ex}}%
  {{\sffamily\Large\bfseries\color{{DeepNavy}}}}}}
\renewcommand\subsection{{\@startsection{{subsection}}{{2}}{{\z@}}%
  {{-2.0ex \@plus -0.6ex \@minus -.2ex}}%
  {{0.8ex \@plus .2ex}}%
  {{\sffamily\large\bfseries\color{{AccentBlue}}}}}}
\renewcommand\subsubsection{{\@startsection{{subsubsection}}{{3}}{{\z@}}%
  {{-1.5ex \@plus -0.4ex \@minus -.2ex}}%
  {{0.5ex \@plus .2ex}}%
  {{\sffamily\normalsize\bfseries\color{{DeepNavy}}}}}}
\makeatother
\pagestyle{{monograph}}

\tcbset{{
  colback=CalloutBg,
  colframe=AccentBlue,
  boxrule=0.8pt,
  arc=3pt,
  left=8pt,right=8pt,top=6pt,bottom=6pt,
  fonttitle=\sffamily\bfseries\small,
}}
\newtcolorbox{{keybox}}[1]{{title=#1,colback=CalloutBg,colframe=AccentBlue}}
\newtcolorbox{{resultbox}}[1]{{title=#1,colback=GreenBg,colframe=AccentTeal}}
\newtcolorbox{{warnbox}}[1]{{title=#1,colback=WarnBg,colframe=AccentAmber}}

\lstset{{
  basicstyle=\ttfamily\footnotesize,
  backgroundcolor=\color{{SoftBg}},
  frame=single,
  rulecolor=\color{{RuleGray}},
  breaklines=true,
  columns=fullflexible,
  xleftmargin=6pt,
  xrightmargin=6pt,
  aboveskip=6pt,
  belowskip=6pt,
}}

\newcolumntype{{Y}}{{>{{\raggedright\arraybackslash}}X}}

\setlength{{\parskip}}{{4.2pt}}
\setlength{{\parindent}}{{0pt}}
\renewcommand{{\arraystretch}}{{1.15}}
\sloppy

\begin{{document}}

% ============================================================================
% TITLE PAGE & EXECUTIVE SUMMARY
% ============================================================================
\thispagestyle{{empty}}

\noindent\colorbox{{DeepNavy}}{{%
  \begin{{minipage}}{{\dimexpr\textwidth-2\fboxsep-4pt\relax}}
    \vspace{{5pt}}
    \noindent\hspace{{6pt}}\parbox{{\dimexpr\textwidth-2\fboxsep-16pt\relax}}{{%
      {{\sffamily\footnotesize\bfseries\color{{SkyBlue}} TECHNICAL MONOGRAPH \hfill RELEASE \texttt{{v8.0-clean}} (REV 2 --- PEER-REVIEW AUDITED)}}\\[4pt]
      {{\sffamily\LARGE\bfseries\color{{white}} Brain Rewire: A Continuous-Time Virtual Brain Twin Bridge and STC-Inspired Two-Timescale Cascade Model for Multi-Horizon Human Functional Reorganization}}\\[5pt]
      {{\sffamily\footnotesize\color{{RuleGray}} Technical Primer, Literature Review, Mathematical Derivations, Pre-Registered Evaluation across 1,757 Human fMRI Scans (12 Cohorts), Five Read-Only Peer-Review Audits (Stronger Opponents, Single-Arm Power, Active-Minus-Sham DiD, Permutation Null, Baseline-Swap), and Reproducible Architecture}}
    }}
    \vspace{{5pt}}
  \end{{minipage}}
}}

\vspace{{4pt}}

{{\footnotesize
\begin{{tabularx}}{{\textwidth}}{{@{{}}l Y@{{}}}}
\toprule
\textbf{{Project Scope}} & Whole-brain continuous-time generative modeling and macroscopic plasticity inference in humans \\
\textbf{{Empirical Corpus}} & \textbf{{{v8_total_scans:,}}} unique real human fMRI scans across \textbf{{{v8_qc_subs}}} QC-passed participants ({v8_proc_subs} processed) spanning \textbf{{12 public cohorts}} ($\mathrm{{TR}} = 0.555\text{{--}}3.0\,\mathrm{{s}}$; horizons $20\,\mathrm{{min}} \to 26\,\mathrm{{weeks}}$) plus \textbf{{{e4['summary']['controls_total_subjects']}}} control/sham participants across \textbf{{6 real human controls}} \\
\textbf{{Pre-Registration Lock}} & Sealed UTC \texttt{{{_tex(man_orig['frozen_utc'])}}} prior to unblinding external post-intervention scans; clean release sealed in \texttt{{FREEZE\_LOG\_V8\_CLEAN.md}} (8 SHA-256 locked modules, 0.0\,ULP bit-exact verified) \\
\textbf{{Rev 2 Peer-Review Audit}} & Five strictly read-only post-freeze audits (\texttt{{src/brain\_rewire/audits/}}, zero locked files modified) correcting protocol/sample errata and transparently reporting all null, negative, and boundary findings \\
\bottomrule
\end{{tabularx}}
}}

\vspace{{4pt}}

\begin{{resultbox}}{{Executive Abstract \& Calibrated Scientific Summary (Rev 2)}}
\footnotesize
\setlength{{\parskip}}{{2.2pt}}
How does the adult human brain reorganize its macroscopic functional connectivity ($\mathrm{{FC}}_0$) in response to sustained disuse, motor/skill training, non-invasive neuromodulation (rTMS, cTBS), or neurofeedback across horizons spanning four orders of magnitude ($20\,\mathrm{{min}}$ to $26\,\mathrm{{weeks}}$)? \textbf{{Brain Rewire (Version 8)}} couples a continuous-time Multivariate Ornstein--Uhlenbeck (MOU) baseline twin with a closed-loop, \textbf{{synaptic-tagging-and-capture (STC)-inspired macroscopic two-timescale cascade model}}, evaluated under cryptographic pre-registration (Gate A $\to$ SHA-256 Lock $\to$ Gate B) and five read-only peer-review stress tests:
\begin{{enumerate}}
  \setlength{{\itemsep}}{{1.5pt}}\setlength{{\parsep}}{{0pt}}\setlength{{\topsep}}{{1.5pt}}
  \item \textbf{{Two-Timescale Cayley--Smith Baseline Bridge (Suite A, 7 Comparators $\times$ 25 Arms):}} Pairing a continuous-time Hurwitz generator $J_0 = \mathrm{{Re}}(\log M)/\mathrm{{TR}}$ with full-PSD correlated input covariance $\Sigma_{{\mathrm{{in}},0}} = L_0 L_0^\top$ solved via zero-eigendecomposition Patch-1 Cayley--Smith doubling passes \textbf{{{our_sa['n_arms_pass_static_gate']}}} arms ($\mathrm{{FC}}_0\ r = {our_sa['heldout_fc0_r']['mean']:.4f}$, homotopic $\mathrm{{MAE}} = {our_sa['homotopic_mae']['mean']:.4f}$, \textbf{{0.0000}} PSD clipping) vs.\ \textbf{{0/25}} for diagonal-noise VAR(1), diagonal-$\Sigma_{{\mathrm{{in}}}}$ MOU-EC, and MINDy. Audit 2 establishes honestly that static covariance carry-forward ($\mathrm{{FC}}_0\ r = {emp_sa['heldout_fc0_r']['mean']:.4f}$, $\mathrm{{MAE}} = {emp_sa['homotopic_mae']['mean']:.4f}$) and full-noise discrete VAR(1) match static $\mathrm{{FC}}_0$ fidelity; our genuine non-trivial advantages are \textbf{{continuous-time cross-TR dynamics}} with high directed lag-1 asymmetry ($r = {our_sa['heldout_fc_lag_asym_r']['mean']:.4f}$ vs.\ $0.49\text{{--}}0.62$ for diagonal-noise twins and N/A for static covariance) and \textbf{{superior latent fingerprinting}} (\textbf{{{100*fp_a2['two_timescale_cayley_smith_mou']['macro_id_acc_params']:.1f}\%}} single-matrix $J_0$, \textbf{{{100*fp_a2['two_timescale_cayley_smith_mou']['macro_id_acc_joint']:.1f}\%}} joint vs.\ ${100*fp_a2['empirical_cov_carryforward']['macro_id_acc_params']:.1f}\%$ static carry-forward and ${100*fp_a2['var1_full_noise_q']['macro_id_acc_params']:.1f}\%$/${100*fp_a2['var1_full_noise_q']['macro_id_acc_joint']:.1f}\%$ full-noise discrete VAR(1), $n={total_fp_n}$).
  \item \textbf{{Pooled Multi-Horizon Discovery \& Permutation Calibration (\texttt{{V8-E3}} + Audit 4):}} Across pooled multi-horizon change, the 3-parameter STC-inspired core cascade \texttt{{M3\_STC\_Core}} ($\eta, \alpha, \gamma$) unanimously wins BIC, coded EBIC, and exact Chen \& Chen (2008) EBIC on both Joint-7 ($\Delta\chi^2 = +{j7['models']['M3_STC_Core']['delta_chi2_vs_null']:.2f}$) and Joint-11 ($\Delta\chi^2 = +{j11['models']['M3_STC_Core']['delta_chi2_vs_null']:.2f}$), and decisively exceeds our $N_{{\mathrm{{perm}}}}={p7['n_perm']}$ subject-cluster sign-flip permutation null accounting for boundary constraints and unidentifiable nuisance parameters (Joint-7 null 99th $= {p7['M3_null_distribution']['q99']:.2f}$, exact-ODE max $= {p7['top10_exact_ode_certification']['exact_ode_max_null_dchi2']:.2f}$, \textbf{{empirical $p = {p7['M3_null_distribution']['empirical_p_value']:.4f}$}}; Joint-11 null 99th $= {p11['M3_null_distribution']['q99']:.2f}$, exact-ODE max $= {p11['top10_exact_ode_certification']['exact_ode_max_null_dchi2']:.2f}$, \textbf{{empirical $p = {p11['M3_null_distribution']['empirical_p_value']:.4f}$}}). All \textbf{{6 real human control/sham arms ($n=122$)}} yield \textbf{{0/6}} false alarms.
  \item \textbf{{Honest Power, Transfer, External Replication \& Personalization Boundaries (Audits 1, 3, 5):}} We report every limitation plainly: (a) \emph{{single-arm power is limited}}---evaluated individually under the same gate, only \textbf{{{a3['single_arm_power_summary']['clears_ebic_coded_synaptic']}}} active arms clear the coded EBIC synaptic gate (\textbf{{{a3['single_arm_power_summary']['clears_ebic_chen_chen_synaptic']}}} Chen--Chen), showing statistical power derives primarily from multi-cohort pooling; (b) \emph{{LOIO gains are modest and the 26-week holdout fails}} ($M_4$ 11-fold median WB $+{rec_j11_m4['median_wb_mse_pct_gain']:.2f}\%$, Tgt $+{rec_j11_m4['median_tgt_mse_pct_gain']:.2f}\%$; \texttt{{ds007022}} diverges when held out); (c) \emph{{untouched external target-circuit forecasting did not replicate}} ($0/3$ Tgt MSE and failed parallel-group raw Active$-$Sham DiD on \texttt{{ds003037}}/\texttt{{ds001408}}, despite $2/3$ WB/ALFF MSE wins and strong crossover Targeted DiD on \texttt{{ds006693}}, $+5.60\%$/$+5.24\%$); and (d) \emph{{single-scan individual baseline-swap personalization fails overall}} ($n=211$: own twins underperform swapped/group baselines on 6/8 arms due to multiplicative noise amplification vs.\ regression to the mean, succeeding on only 2/8 focal arms: \texttt{{ds008064}} and \texttt{{ds006693\_aOFC}}).
\end{{enumerate}}
\end{{resultbox}}

\newpage
{{\small\setlength{{\parskip}}{{0pt}}
\tableofcontents
}}
\vspace{{5pt}}
\begin{{keybox}}{{How to Read This Rev 2 Monograph (Guide for Newcomers \& Reviewers)}}
\footnotesize
\textbf{{Sections 1--2}} introduce the scientific problem, mathematical notation, and literature (including the corrected Gilson et al.\ 2018 common-input covariance distinction). \textbf{{Section 3}} documents all 12 datasets, OpenNeuro/SciDB DOIs, complete preprocessing provenance, per-cohort coded drive parameters, protocol errata sensitivity (\texttt{{ds001927}} 20\,min, \texttt{{ds000201}} 3\,h partial sleep restriction), and anti-leakage invariants. \textbf{{Section 4}} derives all equations, including both coded and exact Chen--Chen (2008) EBIC penalties plus Self--Liang (1987) / Davies (1987) boundary-inference caveats. \textbf{{Sections 5--8}} present V3$\to$V8 progression, the upgraded 7-model Suite A benchmark, Gate A verification, Gate B discovery with $N_{{\mathrm{{perm}}}}=250$ permutation calibration, and reconciled Table 10 LOIO metrics. \textbf{{Section 9}} presents untouched external replication, 100-parcel robustness, clinical linkage, and full tables for Audits 3 \& 5 (single-arm power, Active$-$Sham DiD/RTM decomposition, and participant baseline-swap personalization). \textbf{{Sections 10--11}} synthesize boundaries and software reproducibility.
\end{{keybox}}

\newpage

% ============================================================================
% SECTION 1: PROJECT OVERVIEW & SCIENTIFIC MOTIVATION
% ============================================================================
\section{{Project Overview \& Scientific Motivation}}

\subsection{{The Central Open Problem}}
Adult human brains are neither static wiring diagrams nor unconstrained plastic sponges. When a person wears a fiberglass arm cast continuously for two weeks, disuse decouples left and right hand somatomotor cortex by $\Delta\mathrm{{FC}}_0 \approx -0.35$ and triggers spontaneous disuse-driven pulses; upon cast removal, connectivity rapidly rebounds toward baseline \cite{{Newbold2020}}. Conversely, 20 minutes of inhibitory $1\,\mathrm{{Hz}}$ repetitive transcranial magnetic stimulation (rTMS) or continuous theta-burst stimulation (cTBS) perturbs focal cortical circuits within minutes \cite{{Howard2020}}, while 26 weeks of daily Braille or musical instrument training subtly redistributes fine-grained sensorimotor connectivity over half a year.

These observations pose a foundational quantitative question at the intersection of systems neuroscience, statistical physics, and dynamical systems:
\begin{{quote}}
\textit{{Can a single, low-dimensional, closed-loop macroscopic plasticity law---inspired by cellular synaptic tagging and capture and parameterized by a handful of universal constants---simultaneously fit and generalize across heterogeneous human fMRI protocols ($\mathrm{{TR}}=0.555\text{{--}}3.0\,\mathrm{{s}}$), distinct perturbation modalities (disuse, motor learning, skill training, rTMS, cTBS, neurofeedback), and horizons spanning four orders of magnitude ($20\,\mathrm{{min}}$ to $26\,\mathrm{{weeks}}$)---and where precisely do its assumptions break down?}}
\end{{quote}}

Answering this question rigorously requires confronting four deeply coupled scientific and numerical bottlenecks simultaneously:
\begin{{enumerate}}
  \item \textbf{{The Sub-TR Correlated-Input Bottleneck (Static vs.\ Dynamical Twin Fidelity):}} Discrete-time autoregressive models with diagonal noise ($\mathrm{{VAR}}(1)$/Diag-$Q$) and classical diagonal-$\Sigma_{{\mathrm{{in}}}}$ Multivariate Ornstein--Uhlenbeck models (\texttt{{MOU-EC}} \cite{{Gilson2016,Gilson2020}}) force spatially diagonal intrinsic innovations. Because resting-state fMRI integrates neural activity over slow repetition times ($\mathrm{{TR}} = 0.555\text{{--}}3.0\,\mathrm{{s}}$), fast sub-TR transcallosal and thalamocortical co-fluctuations appear as instantaneous zero-lag correlations; forcing diagonal $\Sigma_{{\mathrm{{in}}}}$ induces {homo_ratio_min:.1f}$\times$--{homo_ratio_max:.1f}$\times$ errors on bilateral homotopic connections ($\mathrm{{MAE}} \approx 0.20\text{{--}}0.26$). Conversely, static covariance carry-forward matches $\mathrm{{FC}}_0$ trivially but provides zero continuous-time dynamics or lag-asymmetry predictions.
  \item \textbf{{The Non-Normal Differentiability Bottleneck (Solver Stability):}} Cortical effective-connectivity generators $J \in \mathbb{{R}}^{{N\times N}}$ are strongly asymmetric (non-normal). Backpropagating gradients through spectral eigendecomposition of non-normal matrices is ill-conditioned near coalescing eigenvalues, risking exploding gradients or broken Hurwitz stability ($\max_k \mathrm{{Re}}\,\lambda_k(J) \ge 0$).
  \item \textbf{{The Four-Order-of-Magnitude Timescale Paradox (Plasticity Physics):}} A single-rate synaptic plasticity ODE ($\dot{{R}} = \eta \Phi - \lambda(R-1)$) cannot be simultaneously responsive to a 20--30 minute acute rTMS session without saturating over 26 weeks of daily training, nor stable over 26 weeks without becoming unresponsive acutely. Constant-drive approximations also miss diurnal overnight relaxation between daily 30-minute rTMS or 1-hour training sessions.
  \item \textbf{{The Circularity, Boundary-Inference \& Leakage Bottleneck (Epistemic Rigor):}} In computational neuroimaging, evaluating models on tuning cohorts, relying uncritically on asymptotic Wilks $\chi^2$ $p$-values under nonnegativity constraints \cite{{Self1987}} and unidentifiable nuisance parameters \cite{{Davies1987}}, or overlooking overlapping subjects across datasets (\texttt{{sub-cast1}} $\equiv$ \texttt{{sub-MSC02}} and \texttt{{sub-cast2}} $\equiv$ \texttt{{sub-MSC06}} \cite{{Gordon2017,Newbold2020}}) inflates false confidence.
\end{{enumerate}}

\begin{{figure}}[H]
  \centering
  \includegraphics[width=\textwidth]{{{_img("results/master_figures/fig_monograph_1_architecture.png")}}}
  \caption{{\textbf{{End-to-End Brain Rewire (Version 8) System Architecture.}} Resting pre-intervention fMRI defines a personalized continuous-time Hurwitz generator $J_0$ and full-PSD correlated input square-root $L_0$ (Box 1). Focal perturbation drive $u_t^{{\mathrm{{ext}}}}$ is computed strictly \textit{{a priori}} from frozen $J_0$ linear response (Box 2). At every integration substep, Patch-1 Cayley--Smith doubling computes active network covariance $\Sigma_t$ and local activity $a_t$ (Box 3), driving a closed-loop four-state STC-inspired macroscopic cascade ODE (Box 4) that feeds effective synaptic gain $(R_t, g_t)$ back into $(J_t, L_t)$. Exact TR-matched readouts and Patch-1 reverse-mode adjoint gradients (Box 5) drive a strictly nested 6-model SEM-whitened inversion hierarchy $M_0 \subset \dots \subset M_5$ (Box 6).}}
  \label{{fig:architecture}}
\end{{figure}}

\subsection{{Complete Notation \& Symbol Reference}}
Table~\ref{{tab:notation}} summarizes every core mathematical symbol used throughout Sections 3--10.

\begin{{table}}[htbp]
  \centering
  \caption{{Master Mathematical Notation and Physical Interpretation Reference.}}
  \label{{tab:notation}}
  \footnotesize
  \begin{{tabularx}}{{\textwidth}}{{@{{}}l l Y@{{}}}}
    \toprule
    \textbf{{Symbol}} & \textbf{{Domain / Shape}} & \textbf{{Physical / Mathematical Meaning}} \\
    \midrule
    $N$ & $N=200$ (or $100$) & Number of cortical regions of interest (Schaefer-200 7-Network atlas; 100-parcel coarse check) \\
    $\mathrm{{TR}}$ & $[0.555, 3.0]\,\mathrm{{s}}$ & Cohort-specific fMRI BOLD repetition time \\
    $C_0$ & $\mathbb{{R}}_{{\ge 0}}^{{N\times N}}$ & MICA-MICs structural diffusion connectome prior (used only for ridge regularization) \\
    $J_0 = -\mathrm{{diag}}(d_0) + W_0$ & $\mathbb{{R}}^{{N\times N}}$ & Baseline Hurwitz effective-connectivity generator ($\max_k \mathrm{{Re}}\,\lambda_k(J_0) \le -0.05$) \\
    $\Sigma_{{\mathrm{{in}},0}} = L_0 L_0^\top$ & $\mathbb{{S}}_{{\succeq 0}}^{{N\times N}}$ & Full-PSD continuous-time correlated input covariance capturing sub-TR co-fluctuations \\
    $L_0 = \mathrm{{diag}}(L_0) + L_{{0,\mathrm{{off}}}}$ & $\mathbb{{S}}^{{N\times N}}$ & Symmetric PSD matrix square root of $\Sigma_{{\mathrm{{in}},0}}$ decomposed into local vs.\ sub-TR coupling \\
    $\Sigma_0,\ \mathrm{{FC}}_0,\ \mathrm{{ALFF}}$ & $\mathbb{{S}}_{{\succ 0}}^{{N\times N}}, [-1,1]^{{N\times N}}, \mathbb{{R}}_{{>0}}^N$ & Stationary zero-lag covariance, Pearson correlation matrix, and regional variance $\mathrm{{diag}}(\Sigma_0)$ \\
    $M(\mathrm{{TR}}) = e^{{J\cdot\mathrm{{TR}}}}$ & $\mathbb{{R}}^{{N\times N}}$ & Exact discrete-time transition operator at repetition time $\mathrm{{TR}}$; lag-1 asym $= \mathrm{{FC}}_{{\mathrm{{lag}}}} - \mathrm{{FC}}_{{\mathrm{{lag}}}}^\top$ \\
    $u_t^{{\mathrm{{ext}}}}$ & $\mathbb{{R}}_{{>0}}^N$ & Strictly positive external perturbation drive ($u_t^{{\mathrm{{ext}}}} = \mathbf{{1}}$ at rest; linear response under focal stim) \\
    $a_t$ & $\mathbb{{R}}_{{>0}}^N$ & Normalized active network RMS activity $a_{{t,i}} = \sqrt{{\Sigma_{{t,ii}}^{{\mathrm{{active}}}} / \Sigma_{{0,ii}}}}$ ($a_t = \mathbf{{1}}$ at baseline) \\
    $z_t,\ c_t$ & $\mathbb{{R}}^{{N\times N}}$ & Fast labile synaptic-tag-like trace ($\tau_z = 1\,\mathrm{{h}}$) and slow consolidated trace ($\tau_c = 7\,\mathrm{{d}}$) \\
    $R_t$ & $(0.02, 2.5)^{{N\times N}}$ & Effective multiplicative coupling gain $R_{{t,ij}} = \mathrm{{clip}}_{{\mathrm{{smooth}}}}(1 + z_{{t,ij}} + c_{{t,ij}})$, $R_{{t,ii}} = 1$ \\
    $\ell_t,\ g_t = e^{{\ell_t}}$ & $\mathbb{{R}}^N,\ (0.2, 4.5)^N$ & Homeostatic log-gain and multiplicative nodal scaling factor ($\tau_g = 3\,\mathrm{{h}}$) \\
    $\theta_{{M,t}}$ & $\mathbb{{R}}_{{>0}}^N$ & Slow BCM sliding metaplastic threshold ($\tau_\theta = 56\,\mathrm{{d}}$, $\theta_{{M,0}} = \mathbf{{1}}$) \\
    $(\eta, \alpha, \beta, \gamma, \rho)$ & $\mathbb{{R}}_{{\ge 0}}^4 \times [0,1]$ & Five macroscopic cascade parameters: fast tag gain, slow capture, Oja norm, homeostatic gain, directionality \\
    \bottomrule
  \end{{tabularx}}
\end{{table}}

% ============================================================================
% SECTION 2: CURRENT LITERATURE & THEORETICAL FOUNDATIONS
% ============================================================================
\section{{Current Literature \& Theoretical Foundations}}

Brain Rewire sits at the convergence of five distinct research programs that have historically progressed in isolation. Below we review the state of the art in each domain and clarify exact distinctions relative to prior work.

\subsection{{Whole-Brain Virtual Brain Twins \& Generative Connectivity Modeling}}
Biophysical whole-brain models---commonly termed \emph{{Virtual Brain Twins}} (VBTs)---aim to reconstruct individual resting-state functional connectivity from structural connectomes and neural mass or linear stochastic dynamics \cite{{Deco2013,Deco2014,SanzLeon2013,Breakspear2017}}:
\begin{{itemize}}
  \item \textbf{{Nonlinear Neural Mass Twins (The Virtual Brain / Dynamic Mean Field):}} Coupled Wilson--Cowan, Jansen--Rit, or reduced Wong--Wang mean-field models \cite{{Deco2013,Deco2014,SanzLeon2013}} capture rich bifurcation dynamics, but require expensive stochastic numerical integration (minutes to hours per subject), rely heavily on diffusion-tractography scaling heuristics that attenuate inter-hemispheric homotopic fibers, and lack exact closed-form gradients for multi-cohort longitudinal inversion.
  \item \textbf{{Continuous-Time Linear Effective Connectivity (MOU-EC, Gilson et al.):}} Gilson et al.\ \cite{{Gilson2016,Gilson2020}} established the canonical Multivariate Ornstein--Uhlenbeck (MOU-EC) model for fMRI, estimating a directed Jacobian $J$ from zero-lag and lag-1 covariances under a \emph{{strictly diagonal}} intrinsic noise covariance $\Sigma_{{\mathrm{{in}}}}$. Crucially, \textbf{{Gilson et al.\ (2018) \cite{{Gilson2018}} already extended MOU-EC beyond strictly diagonal noise by introducing structured/homotopic off-diagonal common-input covariance terms}} during naturalistic movie viewing. Our Suite A benchmark (Section~\ref{{sec:suite_a}}) verifies that strictly diagonal $\Sigma_{{\mathrm{{in}}}}$ fails $25/25$ homotopic accuracy gates ({homo_ratio_mou:.1f}$\times$ higher homotopic MAE), whereas our Two-Timescale Bridge extends Gilson et al.'s common-input insight to a closed-form \emph{{full-PSD}} inverse-Lyapunov matrix square-root $L_0 = \Sigma_{{\mathrm{{in}},0}}^{{1/2}}$ coupled with zero-eigendecomposition Patch-1 Cayley--Smith doubling and closed-loop plasticity.
  \item \textbf{{Nonlinear Data-Driven ODE Twins (MINDy) \& Static Covariance Baselines:}} Singh et al.\ \cite{{Singh2020}} introduced MINDy, fitting continuous-time nonlinear $\tanh$-ODE dynamics directly from resting fMRI, though its diagonal-noise stochastic rollout suffers substantial homotopic error ($\mathrm{{MAE}} = {mindy_sa['homotopic_mae']['mean']:.4f}$) and lower fingerprinting accuracy (${100*fp_a2['mindy']['macro_id_acc_params']:.1f}\%$). In Rev 2 (Audit 2), we also benchmark directly against \emph{{Empirical Training Covariance Carry-Forward}}, \emph{{Ledoit--Wolf Shrinkage Carry-Forward}} \cite{{Ledoit2004}}, and \emph{{Full-Noise Discrete VAR(1)}} to separate trivial static covariance matching from genuine continuous-time dynamical and fingerprinting lift.
  \item \textbf{{Spectral Dynamic Causal Modeling (spDCM) \& Connectome Fingerprinting:}} Spectral DCM \cite{{Friston2014}} infers directed effective connectivity in the frequency domain via variational Laplace but scales poorly beyond $\sim 10\text{{--}}30$ regions. Connectome fingerprinting \cite{{Finn2015}} established that individual FC profiles identify participants across sessions, providing a stringent test of whether latent generative twin parameters preserve or enhance subject identifiability.
\end{{itemize}}

\subsection{{Human Neuroimaging Evidence of Use-Dependent \& Neuromodulatory Plasticity}}
Precision longitudinal fMRI and randomized neuromodulation trials have mapped macroscopic human reorganization across four orders of magnitude in duration:
\begin{{itemize}}
  \item \textbf{{Acute Neuromodulation ($20\text{{--}}30\,\mathrm{{min}}$):}} Offline inhibitory cTBS targeting anterior vs.\ posterior orbitofrontal networks reorganizes OFC functional connectivity within 15--20 minutes (\texttt{{ds006693}}, Howard et al.\ \cite{{Howard2020}}). Single-session \textbf{{20-minute}} ($1{{,}}200$-pulse) $1\,\mathrm{{Hz}}$ rTMS over frontal, occipital, and temporoparietal targets induces site-specific acute network shifts (\texttt{{ds001927}}), and 30 minutes of infra-low-frequency EEG neurofeedback over right temporoparietal cortex modulates resting FC relative to double-blind sham (\texttt{{ds001408}}, Dobrushina et al.\ \cite{{Dobrushina2020}}).
  \item \textbf{{Acute Motor Adaptation ($45\text{{--}}60\,\mathrm{{min}}$ and 2-Day Washout):}} Rapid reward-based motor learning and $45^\circ$ visuomotor rotation remodel sensorimotor--dorsal-attention networks post-task (\texttt{{ds005598}}, Areshenkoff et al.\ \cite{{Areshenkoff2022}}), while 2-day visuomotor adaptation with washout and overnight consolidation tracks 6 consecutive resting runs (\texttt{{ds004021}}).
  \item \textbf{{Multi-Day to Multi-Week Focal rTMS ($1\text{{--}}6\,\mathrm{{weeks}}$):}} Daily high-frequency ($5\text{{--}}10\,\mathrm{{Hz}}$) rTMS induces cumulative circuit changes across 7 days in motor/premotor circuits (\texttt{{SciData 2025}}), 14 days over left DLPFC in cocaine-use disorder (\texttt{{ds003037}}, Garza-Villarreal et al.\ \cite{{GarzaVillarreal2021}}), and 6 weeks in treatment-resistant depression (\texttt{{ds008064}}), paralleling network-guided clinical TMS studies \cite{{Fox2012,Siddiqi2021}}.
  \item \textbf{{Prolonged Disuse ($14\,\mathrm{{days}}$) \& Long-Horizon Skill Acquisition ($26\,\mathrm{{weeks}}$):}} Daily fMRI during 14 days of dominant-arm casting (\texttt{{ds002766}}, Newbold et al.\ \cite{{Newbold2020}}) revealed pronounced somatomotor disconnection ($\Delta\mathrm{{FC}}_0 \approx -0.35$) and post-cast rebound, while 26 weeks of daily Braille or music training (\texttt{{ds007022}}) tracks long-term cortical consolidation.
  \item \textbf{{Global Arousal Boundary \& Stationary Baselines:}} The Stockholm Sleepy Brain crossover study (\texttt{{ds000201}}, Nilsonne et al.\ \cite{{Nilsonne2017}}) applies \textbf{{3-hour partial sleep restriction}} (sleep limited to $3\,\mathrm{{h}}$ vs.\ normal sleep; corrected from Rev 1's erroneous ``24\,h total deprivation'' description), probing global ascending arousal shifts distinct from focal synaptic wiring. The Midnight Scan Club (\texttt{{ds000224}}, Gordon et al.\ \cite{{Gordon2017}}) supplies a multi-session stationary benchmark after excluding overlapping cast subjects \texttt{{sub-MSC02}} and \texttt{{sub-MSC06}}.
\end{{itemize}}

\subsection{{Cellular Plasticity Theory Motivating Our Macroscopic Cascade}}
Classical biophysical theory motivates why neural reorganization models require multiple interacting timescales \cite{{Bienenstock1982,Oja1982,Turrigiano2008,Frey1997,Clopath2008,Redondo2011,Zenke2013,Zenke2017}}: (1) \textbf{{BCM sliding threshold}} ($\tau_\theta \dot{{\theta}}_M = a^2 - \theta_M$) prevents unbounded Hebbian divergence; (2) \textbf{{Oja heterosynaptic row normalization}} conserves total incoming synaptic weight; (3) \textbf{{fast homeostatic gain scaling}} ($g_i = \exp(\ell_i)$, $\tau_g \sim \text{{hours}}$) stabilizes regional firing/ALFF during sustained disuse while relaxing overnight during pulsed protocols; and (4) \textbf{{Synaptic Tagging and Capture (STC)}} couples a fast labile early-LTP/LTD tag $z_{{ij}}$ ($\tau_z \sim 1\,\mathrm{{h}}$) to slow structural capture $c_{{ij}}$ ($\tau_c \sim \text{{days}}$). \emph{{Important epistemic caveat:}} resting-state fMRI measures macroscopic hemodynamic covariances rather than dendritic spines or plasticity-related proteins; accordingly, we strictly interpret \texttt{{M3\_STC\_Core}} as an \textbf{{STC-inspired macroscopic two-timescale cascade model}}, not as direct cellular verification of molecular STC.

\begin{{table}}[htbp]
  \centering
  \caption{{Technical Positioning of Brain Rewire (V8) Relative to Existing Whole-Brain Generative and Plasticity Frameworks.}}
  \label{{tab:lit_compare}}
  \scriptsize
  \setlength{{\tabcolsep}}{{3.2pt}}
  \begin{{tabularx}}{{\textwidth}}{{@{{}}Y c c c c c c@{{}}}}
    \toprule
    \textbf{{Framework}} & \textbf{{Cont.\ Time}} & \textbf{{Sub-TR}} & \textbf{{Zero-\texttt{{eig}}}} & \textbf{{Closed-Loop}} & \textbf{{Multi-Horizon}} & \textbf{{Pre-Reg.\ /}} \\
     & \textbf{{(Any TR)}} & \textbf{{Correlated $\Sigma_{{\mathrm{{in}}}}$}} & \textbf{{Adjoint VJP}} & \textbf{{Plasticity}} & \textbf{{(20m--26w)}} & \textbf{{Controls}} \\
    \midrule
    Empirical / Ledoit--Wolf Cov & No (static) & Full (static) & N/A & No & No & No \\
    Full-Noise Discrete VAR(1) & No (TR-locked) & Full $Q(\mathrm{{TR}})$ & N/A & No & No & No \\
    MOU-EC \cite{{Gilson2016,Gilson2020}} / Ext.\ \cite{{Gilson2018}} & Yes & Diag / Homot.\cite{{Gilson2018}} & Partial & No & No & No \\
    MINDy \cite{{Singh2020}} & Yes & No (diag) & N/A & No & No & No \\
    Spectral DCM \cite{{Friston2014}} / TVB \cite{{Deco2014}} & Yes & Low-dim / No & Laplace / No & Rarely & No & No \\
    \midrule
    \textbf{{Brain Rewire V8 (Ours)}} & \textbf{{Yes}} & \textbf{{Full-PSD $L_0$ (0 clip)}} & \textbf{{Yes ($4\times 10^{{-8}}$)}} & \textbf{{Yes (4-state)}} & \textbf{{Yes (12 cohorts)}} & \textbf{{Yes (0/6 FA)}} \\
    \bottomrule
  \end{{tabularx}}
\end{{table}}

% ============================================================================
% SECTION 3: EMPIRICAL CORPUS, PROVENANCE, DRIVE TABLE & GOVERNANCE
% ============================================================================
\section{{Empirical Corpus, Preprocessing Provenance, Coded Drives \& Governance}}

\subsection{{12-Cohort Multi-Horizon Human Neuroimaging Atlas (With Rev 2 Errata)}}
Brain Rewire V8 spans \textbf{{{v8_total_scans:,}}} unique scans from \textbf{{{v8_qc_subs}}} QC-passed participants ({v8_proc_subs} processed) across \textbf{{12 public cohorts}}, plus \textbf{{{e4['summary']['controls_total_subjects']}}} control/sham participants across \textbf{{6 real human control arms}}. Audit 1 programmatically reconciled exact BIDS counts and caught three Rev 1 errata now corrected in Tables~\ref{{tab:corpus}}--\ref{{tab:protocol_sens}}: (i) \texttt{{ds008064}} has $n=23$ processed paired subjects but \textbf{{$n=15$ QC-passed and analyzed}} (all 15 with MADRS; Rev 1 Table 3 listed 23); (ii) \texttt{{ds007022}} applies a deterministic pre-registered cap \texttt{{max\_per\_arm=10}} (10 Braille, 10 Music, 10 Control $= 30$ total) from the larger OpenNeuro v1.1.0 snapshot; and (iii) published durations for \texttt{{ds001927}} ($20\,\mathrm{{min}}$ $1\,\mathrm{{Hz}}$ rTMS) and \texttt{{ds000201}} ($3\,\mathrm{{h}}$ partial sleep restriction) differed from the $30\,\mathrm{{min}}$ and $24\,\mathrm{{h}}$ values hardcoded in frozen \texttt{{cohorts.py}} (sensitivity verified in Table~\ref{{tab:protocol_sens}}).

\begin{{table}}[htbp]
  \centering
  \caption{{Complete 12-Cohort Real Human Neuroimaging Atlas ({v8_total_scans:,} Unique Scans, {v8_qc_subs} QC-Passed / {v8_proc_subs} Processed Participants).}}
  \label{{tab:corpus}}
  \scriptsize
  \setlength{{\tabcolsep}}{{3.0pt}}
  \begin{{tabularx}}{{\textwidth}}{{@{{}}l l c c c Y@{{}}}}
    \toprule
    \textbf{{Cohort ID}} & \textbf{{Perturbation Paradigm (Published Protocol)}} & \textbf{{Horizon}} & \textbf{{TR (s)}} & \textbf{{QC $n$ (Proc)}} & \textbf{{Role in Pre-Registered Evaluation}} \\
    \midrule
    \texttt{{ds002766}} \cite{{Newbold2020}} & Continuous 24/7 dominant-arm casting + recovery & 14\,d (+14\,d) & 2.2 / 1.1 & 3 (3) & Joint-7 core (124 sc); daily disuse \& rebound \\
    \texttt{{ds007022}} & Daily Braille / Music tactile-motor training + Ctrl & 26\,w (182\,d) & 1.41 & 30 (30)$^\dagger$ & Joint-7 core (20 active) + Control 1 ($n=10$) \\
    \texttt{{SciData 2025}} & 7-day daily 10\,Hz motor rTMS + Motor Control & 7\,d & 2.00 & 46 (46) & Joint-7 core (31 active) + Control 2 ($n=15$) \\
    \texttt{{ds006693}} \cite{{Howard2020}} & Acute offline cTBS (aOFC, pOFC) vs.\ sham cTBS & 20\,m & 1.50 & 44 (46) & Joint-7 core (21 aOFC, 23 pOFC) + Control 3 ($n=44$) \\
    \texttt{{ds005598}} \cite{{Areshenkoff2022}} & Acute 1\,h reward motor \& visuomotor rotation & 1\,h & 2.00 & 36 (37) & Joint-7 core (2 paradigms) + OOS motor behavior \\
    \midrule
    \texttt{{ds008064}} & 6-week daily 10\,Hz LH DLPFC rTMS in TRD & 6\,w (42\,d) & 3.00 & \textbf{{15}} (23) & Joint-11 focal expansion + zero-shot MADRS ($n=15$) \\
    \texttt{{ds001927}} & Acute \textbf{{20\,m}} 1\,Hz rTMS at 3 targets (fro, occ, ctr) & \textbf{{20\,m}}$^\ddagger$ & 1.25 & 23 (23) & Joint-11 focal expansion (3 sites; 6 sc/subj) \\
    \midrule
    \texttt{{ds003037}} \cite{{GarzaVillarreal2021}} & 2-week 5\,Hz LH DLPFC rTMS active/sham/x-over & 14\,d & 2.00 & 41 (44) & \textbf{{Untouched External 1}} (22 act, 19 shm, 13 xo) \\
    \texttt{{ds001408}} \cite{{Dobrushina2020}} & 30\,m RH T4--P4 ILF EEG neurofeedback act/sham & 30\,m & 2.00 & 52 (52) & \textbf{{Untouched External 2}} (26 act, 26 shm) \\
    \texttt{{ds004021}} & 2-day 45$^\circ$ visuomotor adapt + washout + overnight & 45\,m--24\,h & 2.00 & 32 (32) & \textbf{{Untouched External 3}} (6-run $z_t$ vs.\ $c_t$ trace) \\
    \midrule
    \texttt{{ds000201}} \cite{{Nilsonne2017}} & \textbf{{3\,h partial sleep restriction}} vs.\ rested x-over & \textbf{{3\,h}}$^\ddagger$ & 2.50 & 78 (80) & Global neuromodulatory arousal boundary ($n=78$) \\
    \texttt{{ds000224}} \cite{{Gordon2017}} & Midnight Scan Club multi-session resting state & 10\,sess & 2.20 & 8$^*$ (10) & Control 4 stationary ($n=8$, Patch-3) + Fingerprinting \\
    \bottomrule
  \end{{tabularx}}
  \vspace{{2pt}}
  \raggedright\scriptsize $^*$Patch-3 excludes overlapping cast subjects \texttt{{sub-MSC02}} ($\equiv$\texttt{{sub-cast1}}) and \texttt{{sub-MSC06}} ($\equiv$\texttt{{sub-cast2}}). $^\dagger$Pre-registered deterministic cap \texttt{{max\_per\_arm=10}} (10 Braille, 10 Music, 10 Control). $^\ddagger$Locked \texttt{{cohorts.py}} simulated $30\,\mathrm{{min}}$ (\texttt{{ds001927}}) and $24\,\mathrm{{h}}$ (\texttt{{ds000201}}); read-only sensitivity rollouts at $20\,\mathrm{{min}}$ and $3\,\mathrm{{h}}$ confirm identical conclusions (Table~\ref{{tab:protocol_sens}}).
\end{{table}}

\begin{{figure}}[H]
  \centering
  \includegraphics[width=\textwidth]{{{_img("results/master_figures/fig_monograph_2_corpus_and_prereg.png")}}}
  \caption{{\textbf{{Empirical Scale and Mandatory Patch-2 Pre-Registration Governance.}} \textbf{{(A)}} All 12 public human cohorts across four orders of magnitude in perturbation horizon ($20\,\mathrm{{min}}$ to $26\,\mathrm{{weeks}}$) and acquisition $\mathrm{{TR}}$ ($1.1\text{{--}}3.0\,\mathrm{{s}}$). \textbf{{(B)}} Cryptographically enforced Gate A $\to$ SHA-256 Freeze Lock $\to$ Gate B workflow guaranteeing zero post-intervention data leakage during solver design and baseline adapter fitting.}}
  \label{{fig:corpus}}
\end{{figure}}

\subsection{{Complete 12-Cohort Preprocessing Provenance \& Per-Cohort Coded Drive Audit (Audit 1)}}
Tables~\ref{{tab:provenance}} and \ref{{tab:drives}} document exact BIDS/SciDB DOIs, registration space, denoising/filtering, motion QC thresholds, and every cohort's exact coded stimulation sign, amplitude, duration, duty cycle, and parcel counts extracted programmatically from locked source code. \textbf{{Transparency Disclosure on Drive Heterogeneity:}} Coded drive amplitudes are \emph{{not}} a single uniform constant across cohorts ($|\mathrm{{amp}}| \in \{{0.25, 0.40, 0.42, 0.45, 0.50, 0.55, 0.65\}}$). Furthermore, two code-vs-config discrepancies exist in locked \texttt{{cohorts.py}}: \texttt{{PREREG\_DRIVES}} lists $+0.30$ for \texttt{{ds007022\_training}} and $+0.45$ for \texttt{{scidata2025\_rtms}}, whereas the cohort builder functions passed $+0.42$ and $\kappa_{{\mathrm{{stim}}}}=0.55$, respectively. Because \texttt{{cohorts.py}} is SHA-256 locked, we document these exact coded values verbatim rather than altering frozen code.

\begin{{table}}[htbp]
  \centering
  \caption{{Audit 1: Complete 12-Cohort BIDS/SciDB DOI, Registration Space, Filtering \& Motion QC Provenance Table.}}
  \label{{tab:provenance}}
  \scriptsize
  \setlength{{\tabcolsep}}{{2.4pt}}
  \begin{{tabularx}}{{\textwidth}}{{@{{}}l l c Y Y Y@{{}}}}
    \toprule
    \textbf{{Cohort}} & \textbf{{Dataset DOI}} & \textbf{{Proc/QC}} & \textbf{{Source Space / Reg.}} & \textbf{{Filtering \& Confounds}} & \textbf{{Motion / QC}} \\
    \midrule
    {prov_rows_tex}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\begin{{table}}[htbp]
  \centering
  \caption{{Audit 1: Complete Per-Cohort Coded Drive Parameters (\texttt{{constants\_vary\_across\_cohorts = True}}).}}
  \label{{tab:drives}}
  \scriptsize
  \setlength{{\tabcolsep}}{{2.6pt}}
  \begin{{tabularx}}{{\textwidth}}{{@{{}}l l c Y c c c@{{}}}}
    \toprule
    \textbf{{Cohort / Arm}} & \textbf{{Physics}} & \textbf{{Coded Amp}} & \textbf{{Coded Duration}} & \textbf{{Duty}} & \textbf{{\#Stim/\#Circ}} & \textbf{{Audit Flag}} \\
    \midrule
    {drive_rows_tex}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\begin{{table}}[H]
  \centering
  \caption{{Audit 1: Read-Only Protocol Discrepancy Sensitivity Check Under Frozen \texttt{{J11 M3\_STC\_Core}} (All Values: Coded $\to$ Corrected; Zero Locked Files Modified).}}
  \label{{tab:protocol_sens}}
  \scriptsize
  \setlength{{\tabcolsep}}{{2.6pt}}
  \begin{{tabularx}}{{\textwidth}}{{@{{}}Y c c c c c@{{}}}}
    \toprule
    \textbf{{Cohort}} & \textbf{{Duration}} & \textbf{{WB MSE Gain}} & \textbf{{Tgt MSE Gain}} & \textbf{{WB Cos}} & \textbf{{ALFF Gain}} \\
    \midrule
    {sens_rows_tex}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

Table~\ref{{tab:protocol_sens}} verifies that correcting both protocol duration errata leaves every scientific conclusion completely intact: on \texttt{{ds001927}} ($30\,\mathrm{{min}} \to 20\,\mathrm{{min}}$), targeted MSE actually \emph{{improves slightly}} on all three cortical targets while whole-brain cosines shift by $<0.004$; on \texttt{{ds000201}} ($24\,\mathrm{{h}} \to 3\,\mathrm{{h}}$ partial sleep restriction), the identical focal-vs-global arousal dissociation persists ($+55.9\%$ ALFF MSE gain vs.\ $-164.5\%$ WB $\mathrm{{FC}}_0$ MSE, $\cos = -0.344$).

\subsection{{Four Non-Negotiable Scientific Invariants}}
\begin{{keybox}}{{Mandatory Invariants Enforced by Automated Unit Tests \& Runtime Guards}}
\footnotesize
\begin{{enumerate}}
  \setlength{{\itemsep}}{{1.5pt}}\setlength{{\parsep}}{{0pt}}
  \item \textbf{{Mandatory Patch 1 (Differentiable Cayley--Smith Sole Solver):}} Continuous Lyapunov equations and their reverse-mode adjoints are solved exclusively via Cayley-transformed Smith doubling; eigendecomposition backpropagation on non-normal $J$ is permanently forbidden.
  \item \textbf{{Mandatory Patch 2 (Decoupled Gate A / SHA-256 Freeze / Gate B Protocol):}} Numerical audits (\texttt{{V8-E0}}), forward non-degeneracy timescale selection (\texttt{{V8-E0.5}}), synthetic recovery (\texttt{{V8-E1}}), and baseline adapters (\texttt{{V8-E2}}) pass strictly before sealing SHA-256 checksums and unblinding post-intervention scans (\texttt{{V8-E3..E5}}).
  \item \textbf{{Mandatory Patch 3 (MSC/Cast Subject-Leakage Firewall):}} \texttt{{assert\_no\_leaked\_subject()}} and \texttt{{validate\_msc\_false\_alarm\_cohort()}} raise \texttt{{SubjectLeakageError}} if \texttt{{sub-MSC02}} or \texttt{{sub-MSC06}} enters any MSC control or prior calculation.
  \item \textbf{{V4 Invariant 2 (Full-Rank Basis Guard):}} The algebraically redundant \texttt{{average}} rule ($0.5\,\text{{recv}} + 0.5\,\text{{send}}$) is hard-rejected via \texttt{{assert\_v4\_full\_rank\_rules()}}.
\end{{enumerate}}
\end{{keybox}}

% ============================================================================
% SECTION 4: MATHEMATICAL FORMULATION & NUMERICAL METHODOLOGY
% ============================================================================
\section{{Mathematical Formulation \& Numerical Methodology}}

\subsection{{Two-Timescale Continuous-Time MOU Bridge \& Patch-1 Cayley--Smith Solver}}
We model resting-state mesoscale cortical fluctuations $x(t) \in \mathbb{{R}}^N$ as a continuous-time Multivariate Ornstein--Uhlenbeck (MOU) stochastic differential equation:
\begin{{equation}}
  \mathrm{{d}}x(t) = J\, x(t)\,\mathrm{{d}}t + L\,\mathrm{{d}}W(t), \qquad \Sigma_{{\mathrm{{in}}}} \equiv L L^\top \succeq 0,
  \label{{eq:mou_sde}}
\end{{equation}}
where $J = -\mathrm{{diag}}(d) + W \in \mathbb{{R}}^{{N\times N}}$ is strictly Hurwitz ($\alpha(J) \equiv \max_k \mathrm{{Re}}\,\lambda_k(J) < 0$), $d_i > 0$ are regional self-decay rates, $W_{{ij}}$ ($W_{{ii}} = 0$) encodes slow effective directed coupling, and $L\,\mathrm{{d}}W(t)$ represents spatially correlated sub-TR neural input innovations with positive-semidefinite covariance $\Sigma_{{\mathrm{{in}}}} \succeq 0$. Its exact stationary zero-lag covariance $\Sigma_0 = \mathbb{{E}}[x(t)x(t)^\top]$ satisfies the continuous-time algebraic Lyapunov equation:
\begin{{equation}}
  J\,\Sigma_0 + \Sigma_0\,J^\top + \Sigma_{{\mathrm{{in}}}} = 0.
  \label{{eq:cont_lyap}}
\end{{equation}}

\textbf{{Exact Cayley Transform Equivalence (Patch 1).}} For deterministic shift $\alpha = \mathrm{{clip}}(\sqrt{{N}}/\|J\|_F,\ 0.05,\ 10.0)$, define $B = I - \alpha J$ and construct the discrete Cayley pair:
\begin{{equation}}
  \tilde{{A}} = (I - \alpha J)^{{-1}}(I + \alpha J), \qquad \tilde{{Q}} = 2\alpha\,(I - \alpha J)^{{-1}}\,\Sigma_{{\mathrm{{in}}}}\,(I - \alpha J^\top)^{{-1}},
  \label{{eq:cayley}}
\end{{equation}}
solved via quadratically convergent \textbf{{Smith doubling}} \cite{{Smith1968}}:
\begin{{equation}}
  A_0 = \tilde{{A}},\quad S_0 = \tilde{{Q}}; \qquad S_{{k+1}} = S_k + A_k S_k A_k^\top, \quad A_{{k+1}} = A_k^2,
  \label{{eq:smith}}
\end{{equation}}
reaching machine precision ($<10^{{-12}}$ vs.\ Bartels--Stewart) in $12\text{{--}}16$ matrix multiplications with zero eigendecompositions. Sampling \eqref{{eq:mou_sde}} at any cohort's repetition time $\mathrm{{TR}} > 0$ yields:
\begin{{equation}}
  M(\mathrm{{TR}}) = \exp(J\cdot\mathrm{{TR}}), \qquad \Sigma_{{\mathrm{{lag}}}}(\mathrm{{TR}}) = M(\mathrm{{TR}})\,\Sigma_0, \qquad Q(\mathrm{{TR}}) = \Sigma_0 - M(\mathrm{{TR}})\,\Sigma_0\,M(\mathrm{{TR}})^\top \succeq 0.
  \label{{eq:tr_sample}}
\end{{equation}}

\textbf{{Pre-Intervention Baseline Adapter Fitting.}} Strictly on pre-intervention resting frames, we estimate $M(\mathrm{{TR}})$ via row-wise MICA-MICs structurally regularized ridge regression \cite{{Royer2022}}, enforce spectral radius $\rho(M) \le 0.94$ and real eigenvalue floor $\mathrm{{Re}}\,\lambda(M) \ge 0.08$, recover $J_0 = \mathrm{{Re}}(\log M)/\mathrm{{TR}}$ (Hurwitz margin $\le -0.08$), and invert \eqref{{eq:cont_lyap}} for correlated input covariance:
\begin{{equation}}
  \Sigma_{{\mathrm{{in}},0}} = \Pi_{{\succeq 10^{{-4}}}}\!\Big(-\big(J_0\,\Sigma_{{0,\mathrm{{reg}}}} + \Sigma_{{0,\mathrm{{reg}}}}\,J_0^\top\big)\Big), \qquad L_0 = \Sigma_{{\mathrm{{in}},0}}^{{1/2}} = \mathrm{{diag}}(L_0) + L_{{0,\mathrm{{off}}}}.
  \label{{eq:inv_lyap}}
\end{{equation}}
Across all \textbf{{25/25}} human baseline arms, $\Sigma_{{\mathrm{{in}},0}}$ is naturally positive definite with \textbf{{0.0000}} negative-eigenvalue clipping energy fraction.

\subsection{{Closed-Loop Coupling, Gram PSD Guarantee \& Frozen-$J_0$ Linear Response}}
During plasticity evolution, effective multiplicative synaptic gain $R_t \in (0.02, 2.5)^{{N\times N}}$ ($R_{{t,ii}}=1$) and homeostatic nodal gain $g_t = \exp(\ell_t) \in (0.2, 4.5)^N$ co-modulate slow effective wiring and fast sub-TR coupling:
\begin{{align}}
  W_t &= W_0 \odot R_t, & J_t &= -\mathrm{{diag}}(d_0) + \mathrm{{diag}}(g_t)\,W_t, \label{{eq:jt}} \\
  L_t &= \mathrm{{diag}}(L_0) + R_t \odot L_{{0,\mathrm{{off}}}}, & B_t &= \mathrm{{diag}}(g_t \odot u_t^{{\mathrm{{ext}}}})\,L_t, & \Sigma_{{\mathrm{{in}},t}}^{{\mathrm{{active}}}} &= B_t B_t^\top \succeq 0, \label{{eq:q_gram}}
\end{{align}}
guaranteeing $\Sigma_{{\mathrm{{in}},t}}^{{\mathrm{{active}}}} \succeq 0$ everywhere without eigenvalue clipping. Solving $J_t \Sigma_t^{{\mathrm{{active}}}} + \Sigma_t^{{\mathrm{{active}}}} J_t^\top + \Sigma_{{\mathrm{{in}},t}}^{{\mathrm{{active}}}} = 0$ via Cayley--Smith doubling yields normalized activity $a_{{t,i}} = \sqrt{{\Sigma_{{t,ii}}^{{\mathrm{{active}}}} / \Sigma_{{0,ii}}^{{\mathrm{{ref}}}}}}$, with $\Sigma_{{0,ii}}^{{\mathrm{{ref}}}}$ cached directly on \texttt{{MOUBaseline}} (eliminating CPython \texttt{{id()}} GC cache aliasing; Section~\ref{{sec:integrity_catch}}). For focal neuromodulation with published MNI stimulation mask $b_{{\mathrm{{stim}}}} \in \{{-1, 0, +1\}}^N$ and amplitude $\kappa_{{\mathrm{{stim}}}} > 0$, frozen-$J_0$ linear perturbation theory sets $u_{{\mathrm{{stim}}}}^{{\mathrm{{ext}}}} = \exp(\kappa_{{\mathrm{{stim}}}} \Delta x_{{\mathrm{{lin}}}} / \|\Delta x_{{\mathrm{{lin}}}}\|_\infty)$ where $\Delta x_{{\mathrm{{lin}}}} = -J_0^{{-1}} b_{{\mathrm{{stim}}}}$.

\subsection{{Closed-Loop STC-Inspired Macroscopic Two-Timescale Cascade ODE}}
Effective coupling gain $R_{{t,ij}} = \mathrm{{clip}}_{{\mathrm{{smooth}}}}(1 + z_{{t,ij}} + c_{{t,ij}})$ decomposes into a fast labile trace $z_{{ij}}$ and a slow consolidated trace $c_{{ij}}$, coupled with homeostatic log-gain $\ell_i$ and slow BCM sliding threshold $\theta_{{M,i}}$ \cite{{Frey1997,Clopath2008,Bienenstock1982,Oja1982,Turrigiano2008}}:
\begin{{align}}
  \tau_z\,\frac{{\mathrm{{d}}z_{{ij}}}}{{\mathrm{{d}}t}} &= \eta\,\Phi_{{ij}}(a_t, \theta_{{M,t}}; \rho) - z_{{ij}}, \qquad (i \ne j), \label{{eq:ode_z}} \\
  \tau_c\,\frac{{\mathrm{{d}}c_{{ij}}}}{{\mathrm{{d}}t}} &= \alpha\,z_{{ij}} - \beta\,H_{{ij}}(R_t, g_t) - \lambda_{{\mathrm{{rec}}}}(a_t, c_{{ij}})\,c_{{ij}}, \qquad (i \ne j), \label{{eq:ode_c}} \\
  \tau_\theta\,\frac{{\mathrm{{d}}\theta_{{M,i}}}}{{\mathrm{{d}}t}} &= a_{{t,i}}^2 - \theta_{{M,i}}, \qquad \tau_g\,\frac{{\mathrm{{d}}\ell_i}}{{\mathrm{{d}}t}} = -\gamma\,(a_{{t,i}} - 1) - \ell_i, \qquad g_{{t,i}} = \exp(\ell_{{t,i}}), \label{{eq:ode_th}}
\end{{align}}
with directed BCM kernel $\phi_i = \tanh(a_{{t,i}}(a_{{t,i}} - \theta_{{M,i}}))$, $\Phi_{{ij}}(\rho) = (1-\rho)\phi_i a_{{t,j}} + \rho a_{{t,i}}\phi_j$, effective-coupling Oja row normalization $H_{{ij}} = (g_{{t,i}}\sum_{{k\ne i}} A_{{\mathrm{{norm}},ik}} R_{{t,ik}} - 1)R_{{t,ij}}$, and canonical Gate A timescales $\tau_z = 1.0\,\mathrm{{h}}$, $\tau_c = 7.0\,\mathrm{{d}}$, $\tau_g = 3.0\,\mathrm{{h}}$, $\tau_\theta = 56.0\,\mathrm{{d}}$. Resting equilibrium $(z=0, c=0, \ell=0, \theta_M=\mathbf{{1}}, u^{{\mathrm{{ext}}}}=\mathbf{{1}})$ is an exact fixed point ($2.86 \times 10^{{-17}}$ max RHS norm).

\subsection{{Pulsed Schedules, ETD-Projective Integrator \& Patch-1 Adjoint VJP}}
Multi-week pulsed protocols ($30\text{{--}}60\,\mathrm{{min}}$ active + $23\text{{--}}23.5\,\mathrm{{h}}$ rest per day) are integrated using a \textbf{{2-Stage Exponential Time Differencing (ETD) Projective Macro-Cycle Integrator}} \cite{{Cox2002,Kevrekidis2003}} matching exact day-by-day integration across 182 days on real 200-ROI \texttt{{ds007022}} to relative error $9.25 \times 10^{{-4}} \le 10^{{-3}}$. Reverse-mode differentiation solves the adjoint continuous Lyapunov equation $J^\top P + P J + G = 0$ via the exact same Cayley--Smith routine ($\partial\mathcal{{L}}/\partial\Sigma_{{\mathrm{{in}}}} = P$, $\partial\mathcal{{L}}/\partial J = 2P\Sigma$), yielding end-to-end parameter gradients matching central finite differences to $\mathbf{{{_sci(e0['gate3_patch1_adjoint_vjp']['max_rel_err'])}}} \le 10^{{-7}}$.

\subsection{{Strictly Nested 6-Model Inversion, Exact EBIC Formulas \& Boundary Inference}}
We fit the strictly nested hierarchy $M_0\,(0) \subset M_1\,(\gamma,1) \subset M_2\,(\eta,\gamma,2) \subset M_3\,(\eta,\alpha,\gamma,3) \subset M_4\,(+\beta,4) \subset M_5\,(+\rho,5)$ across four SEM-whitened channels: upper-triangular $\Delta\mathrm{{FC}}_0$, regional $\Delta\log\mathrm{{ALFF}}$, lag-1 asymmetry $\Delta\mathrm{{FC}}_{{\mathrm{{lag,asym}}}}$, and unbiased excess redistribution variance $\widehat{{V}}_{{\mathrm{{unbiased}}}} = \mathrm{{Var}}_e(\bar{{d}}_e) - \frac{{1}}{{n(n-1)}}\sum_s \mathrm{{Var}}_e(d_{{s,e}}-\bar{{d}}_e)$. Pooled noise variance $v_{{\mathrm{{proj}}}}$ is estimated strictly from pre-intervention residuals / subject SEM, defining $\Delta\chi^2 = (\mathrm{{RSS}}_0 - \mathrm{{RSS}}_k)/v_{{\mathrm{{proj}}}}$.

\begin{{warnbox}}{{Rev 2 Statistical Audit Clarification: Coded vs.\ Chen--Chen (2008) EBIC \& Boundary $\chi^2$}}
\footnotesize
\begin{{enumerate}}
  \setlength{{\itemsep}}{{1.5pt}}\setlength{{\parsep}}{{0pt}}
  \item \textbf{{Exact Coded vs.\ Combinatorial EBIC Penalty:}} Locked \texttt{{inversion.py}} (line 813) implements a linear per-parameter EBIC penalty, whereas Chen \& Chen (2008) \cite{{Chen2008}} uses the combinatorial model-space prior $\ln\binom{{p}}{{k}}$ ($p=5$, $\gamma_{{\mathrm{{EBIC}}}}=0.5$):
  \[
    \mathrm{{EBIC}}^{{\mathrm{{coded}}}}_k = \chi^2_k + k\!\left[\max(\ln n_{{\mathrm{{eff}}}}, 6.0) + 2\gamma_{{\mathrm{{EBIC}}}}\ln 5\right], \qquad
    \mathrm{{EBIC}}^{{\mathrm{{CC}}}}_k = \chi^2_k + k\max(\ln n_{{\mathrm{{eff}}}}, 6.0) + 2\gamma_{{\mathrm{{EBIC}}}}\ln\binom{{5}}{{k}}.
  \]
  At $k=3$ on Joint-11 ($n_{{\mathrm{{eff}}}}=416$), the coded penalty ($22.92$) is \textbf{{strictly more conservative}} than exact Chen \& Chen ($20.39$). Rev 2 Tables~\ref{{tab:e3_j7}} and \ref{{tab:e3_j11}} report \textbf{{both}} penalties side by side; \texttt{{M3\_STC\_Core}} wins unanimously under both.
  \item \textbf{{Non-Standard Asymptotics (Self--Liang 1987; Davies 1987):}} Because $(\eta, \alpha, \gamma) \ge 0$ lie on a parameter boundary under $H_0$ \cite{{Self1987}} and $\alpha$ becomes unidentifiable when $\eta = 0$ \cite{{Davies1987}}, standard 3-df Wilks $\chi^2$ $p$-values are only nominal reference bounds. Rev 2 therefore calibrates inference directly against an empirical $N_{{\mathrm{{perm}}}}={p7['n_perm']}$ subject-cluster sign-flip permutation null (Audit 4, Table~\ref{{tab:perm_null}}).
\end{{enumerate}}
\end{{warnbox}}

% ============================================================================
% SECTION 5: SCIENTIFIC EVOLUTION (V3 -> V8)
% ============================================================================
\section{{Scientific Evolution: Iterative Hypothesis Testing (V3 $\to$ V8)}}

Table~\ref{{tab:progression}} documents the programmatically verified progression from V3 through V8, where each architectural transition addressed a concrete empirical failure of the preceding version: V3$\to$V4 eliminated sub-TR homotopic attenuation via full-PSD Cayley--Smith MOU; V4/V5$\to$V6 introduced sliding-threshold BCM ($3.38\sigma$) but suffered open-loop 26-week blowup ($9.9\times$); V6$\to$V7 closed the activity feedback loop ($v_{{\mathrm{{proj}}}}={v7_e3['joint7_nested_inversion']['projected_noise_var']:.1f}$) but could not reconcile acute 30\,m and 26\,w horizons with one rate; V7$\to$V8 introduced the two-timescale STC-inspired cascade, pulsed duty cycles, frozen-$J_0$ linear response, and three untouched external cohorts.

\begin{{table}}[htbp]
  \centering
  \caption{{Programmatically Verified Scientific Progression from Version 3 to Version 8 (Parsed Directly from Locked Disk JSONs).}}
  \label{{tab:progression}}
  \scriptsize
  \setlength{{\tabcolsep}}{{3.2pt}}
  \begin{{tabularx}}{{\textwidth}}{{@{{}}c c c c l Y Y@{{}}}}
    \toprule
    \textbf{{Ver.}} & \textbf{{Scans}} & \textbf{{QC $n$}} & \textbf{{Adapt.}} & \textbf{{Formulation}} & \textbf{{Locked Joint Inversion Result}} & \textbf{{LOIO / External Validation}} \\
    \midrule
    \textbf{{V3}} & 124 & 3 & 0/0 & Discrete VAR(1) + 4-rule & Single-cohort \texttt{{ds002766}} (sub-TR bias) & None \\
    \textbf{{V4}} & 510 & 89 & {n_ad_v4}/{n_ad_v4} & Cont.\ MOU + 5-rule lin. & Joint-3 \texttt{{{_tex(v4_e4['joint_result']['predicted_label'])}}} ($v_{{\mathrm{{proj}}}}={v4_e4['joint_result']['projected_noise_var']:,.0f}$) & 3-fold LOIO (0/3 WB) \\
    \textbf{{V5}} & 510 & 89 & {n_ad_v4}/{n_ad_v4} & Open-loop BCM/Het/Gain & Joint-3 \texttt{{{_tex(v5_e4['joint_result']['predicted_label'])}}} ($v_{{\mathrm{{proj}}}}={v5_e4['joint_result']['projected_noise_var']:.1f}$) & 3-fold LOIO (0/3 WB) \\
    \textbf{{V6}} & 1,015 & 177 & {n_ad_v6}/{n_ad_v6} & Open-loop 32-subset BCM & Joint-7 \texttt{{{_tex(v6_e4['joint7_result']['predicted_label'])}}} ($3.38\sigma$, Fold-2 $9.9\times$ blowup) & 7-fold LOIO (5/7 WB) \\
    \textbf{{V7}} & 1,359 & 283 & {n_ad_v7}/{n_ad_v7} & Single-rate closed $M_0\text{{--}}M_4$ & Joint-7 \texttt{{{_tex(v7_e3['joint7_nested_inversion']['winner_ebic'])}}} ($M_4\,\Delta\chi^2={v7_e3['joint7_nested_inversion']['models']['M4_Full_Unified']['delta_chi2_vs_null']:.2f}$) & 5-arm ext.\ ({v7_e5['summary']['m4_wb_beats_frozen']} WB, {v7_e5['summary']['m4_tgt_beats_frozen']} Tgt) \\
    \textbf{{V8}} & \textbf{{{v8_total_scans:,}}} & \textbf{{{v8_qc_subs}}} & \textbf{{{n_ad_v8}/{n_ad_v8}}} & \textbf{{Two-timescale STC-insp.}} & \textbf{{J7/J11 \texttt{{M3\_STC\_Core}} unanimous}} ($\Delta\chi^2=+47.10/+38.26$, perm $p={p7['M3_null_distribution']['empirical_p_value']:.4f}$) & \textbf{{0/6 Ctrl FA; modest LOIO; 2/3 Ext WB \& ALFF, 0/3 Tgt}} \\
    \bottomrule
  \end{{tabularx}}
\end{{table}}

% ============================================================================
% SECTION 6: SUITE A VIRTUAL BRAIN TWIN BENCHMARK & FINGERPRINTING (AUDIT 2)
% ============================================================================
\section{{Benchmark 1: Upgraded 7-Model Suite A Comparison \& Fingerprinting (Audit 2)}}
\label{{sec:suite_a}}

To isolate what our continuous-time full-PSD MOU bridge genuinely contributes beyond static covariance preservation, Audit 2 expanded Suite A across \textbf{{all 25/25 pre-intervention arms}} and all \textbf{{3 multi-session fingerprinting cohorts ($n={total_fp_n}$)}} with three stronger baseline opponents: \textbf{{Empirical Training Covariance Carry-Forward}} ($\hat{{\Sigma}}_{{\mathrm{{test}}}} = \Sigma_{{\mathrm{{train}}}}$), \textbf{{Ledoit--Wolf Shrinkage Carry-Forward}} \cite{{Ledoit2004}}, and \textbf{{Full-Noise Discrete VAR(1)}} (unconstrained $Q = \Sigma_0 - M\Sigma_0 M^\top$), while adding held-out \textbf{{directed lag-1 asymmetry $r$}} ($\mathrm{{FC}}_{{\mathrm{{lag}}}} - \mathrm{{FC}}_{{\mathrm{{lag}}}}^\top$).

\begin{{table}}[htbp]
  \centering
  \caption{{Audit 2 Upgraded Suite A Benchmark: 7 Models $\times$ 25 Pre-Intervention Arms + $n={total_fp_n}$ Fingerprinting.}}
  \label{{tab:suite_a}}
  \scriptsize
  \setlength{{\tabcolsep}}{{2.4pt}}
  \begin{{tabularx}}{{\textwidth}}{{@{{}}Y c c c c c c c c@{{}}}}
    \toprule
    \textbf{{Baseline Model}} & \textbf{{Dyn/Cont}} & \textbf{{$\mathrm{{FC}}_0\ r$}} & \textbf{{Homo.\ MAE}} & \textbf{{Lag-$r$}} & \textbf{{Lag-Asym $r$}} & \textbf{{Clip}} & \textbf{{Pass}} & \textbf{{ID (Par/Jnt)}} \\
    \midrule
    {suite_a7_rows_tex}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\begin{{table}}[htbp]
  \centering
  \caption{{Audit 2 Multi-Session Subject Fingerprinting (Test--Retest Top-1 Identification Accuracy, $n={total_fp_n}$).}}
  \label{{tab:fingerprinting}}
  \scriptsize
  \setlength{{\tabcolsep}}{{3.0pt}}
  \begin{{tabularx}}{{\textwidth}}{{@{{}}Y c c c c c c@{{}}}}
    \toprule
    \textbf{{Cohort (Test--Retest Split)}} & \textbf{{Emp/LW Cov}} & \textbf{{Full-VAR $M$}} & \textbf{{Full-VAR Jnt}} & \textbf{{MINDy $W$}} & \textbf{{Ours $J_0$}} & \textbf{{Ours Joint ($J_0+L_{{0,\mathrm{{off}}}}$)}} \\
    \midrule
    {fp7_rows_tex}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\begin{{keybox}}{{Honest Disentanglement: Static Carry-Forward vs.\ Continuous-Time Dynamical \& Fingerprinting Lift}}
\footnotesize
Table~\ref{{tab:suite_a}} clarifies a crucial peer-review distinction: \textbf{{static empirical covariance ($\mathrm{{FC}}_0\ r = {emp_sa['heldout_fc0_r']['mean']:.4f}$, Homo.\ MAE $= {emp_sa['homotopic_mae']['mean']:.4f}$), Ledoit--Wolf shrinkage (${lw_sa['heldout_fc0_r']['mean']:.4f}$ / ${lw_sa['homotopic_mae']['mean']:.4f}$), and full-noise discrete VAR(1) (${var1f_sa['heldout_fc0_r']['mean']:.4f}$ / ${var1f_sa['homotopic_mae']['mean']:.4f}$) all pass 25/25 static gates and match our static $\mathrm{{FC}}_0$ accuracy}}, confirming that our static $\mathrm{{FC}}_0$ fidelity is inherited from exact inverse-Lyapunov matching rather than a dynamical free lunch. Conversely, diagonal-noise generative twins (\texttt{{VAR(1)/Diag-Q}}, \texttt{{MOU-EC Diag-$\Sigma_{{\mathrm{{in}}}}$}}, \texttt{{MINDy}}) fail 0/25 arms with $4.4\times\text{{--}}5.7\times$ worse homotopic MAE. Our genuine non-trivial advantages over ALL comparators are threefold:
\begin{{enumerate}}
  \setlength{{\itemsep}}{{1pt}}\setlength{{\parsep}}{{0pt}}
  \item \textbf{{Continuous-Time Cross-TR Generativity:}} Unlike static covariance (no temporal dynamics) and full-noise discrete VAR(1) (locked to a single TR), Two-Timescale MOU operates in continuous time across $\mathrm{{TR}} = 0.555\text{{--}}3.0\,\mathrm{{s}}$ with high held-out lag-TR ($r = {our_sa['heldout_fc_lag_r']['mean']:.4f}$) and \textbf{{directed lag-1 asymmetry}} ($r = {our_sa['heldout_fc_lag_asym_r']['mean']:.4f}$ vs.\ $0.4938\text{{--}}0.6175$ for diagonal-noise models).
  \item \textbf{{Latent Parameter Fingerprinting Lift:}} Single-matrix continuous generator $J_0$ achieves \textbf{{{100*fp_a2['two_timescale_cayley_smith_mou']['macro_id_acc_params']:.1f}\%}} Top-1 accuracy (beating static empirical/LW covariance ${100*fp_a2['empirical_cov_carryforward']['macro_id_acc_params']:.1f}\%$ and discrete VAR(1) $M$ ${100*fp_a2['var1_full_noise_q']['macro_id_acc_params']:.1f}\%$); joint $(J_0, L_{{0,\mathrm{{off}}}})$ reaches \textbf{{{100*fp_a2['two_timescale_cayley_smith_mou']['macro_id_acc_joint']:.1f}\%}} macro (\textbf{{{100*fp_a2['two_timescale_cayley_smith_mou']['weighted_id_acc_joint']:.1f}\%}} weighted) vs.\ ${100*fp_a2['var1_full_noise_q']['macro_id_acc_joint']:.1f}\%$ for joint full-noise VAR(1).
  \item \textbf{{Differentiable Plasticity Substrate:}} Full-PSD square-root $L_0 = \Sigma_{{\mathrm{{in}},0}}^{{1/2}}$ supports Gram-guaranteed PSD closed-loop plasticity evolution ($0.0000$ clipping) with exact Patch-1 adjoint gradients ($4\times 10^{{-8}}$).
\end{{enumerate}}
\end{{keybox}}

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=0.98\textwidth]{{{_img("results/master_figures/fig_master_1_vbt_suite_a_benchmark.png")}}}
  \caption{{\textbf{{Suite A 25-Arm Generative Twin Comparison \& 3-Cohort Fingerprinting.}} Visual comparison across the four original generative dynamical twins (augmented in Tables~\ref{{tab:suite_a}}--\ref{{tab:fingerprinting}} with static Empirical/Ledoit--Wolf covariance and Full-Noise Discrete VAR(1)).}}
  \label{{fig:suite_a}}
\end{{figure}}

% ============================================================================
% SECTION 7: GATE A PRE-FREEZE VERIFICATION RESULTS
% ============================================================================
\section{{Gate A Pre-Freeze Verification Results (\texttt{{V8-E0}} through \texttt{{V8-E2}})}}

Strictly prior to sealing \texttt{{FREEZE\_LOG\_V8.md}} and opening any post-intervention scan of the untouched external triad, all four Gate A verification stages passed every pre-registered mathematical and synthetic criterion:
\begin{{enumerate}}
  \item \textbf{{Stage \texttt{{V8-E0}} (Core Solver, ETD Macro-Cycle \& Patch-1 Adjoint Audit):}} Exact fixed-point max RHS $= {_sci(e0['gate1_fixed_point_and_null']['fp_max_abs_err'])} \le 10^{{-14}}$; exact Null identity $= 0.0$; 182-day ETD-Projective relative error $= {_sci(e0['gate2_macro_cycle_182d_convergence']['real_200roi_ds007022']['rel_err_dFC0'])} \le 10^{{-3}}$; Patch-1 reverse-mode adjoint max relative error $= \mathbf{{{_sci(e0['gate3_patch1_adjoint_vjp']['max_rel_err'])}}} \le 10^{{-7}}$; worst stress spectral abscissa $= {e0['gate4_hurwitz_spd_stress']['worst_max_real_eig']:.4f} < 0$.
  \item \textbf{{Stage \texttt{{V8-E0.5}} (Pre-Freeze Non-Degeneracy Gate):}} Under one canonical parameter vector, target $|\Delta\mathrm{{FC}}_0| \ge 0.005$ simultaneously at $30\,\mathrm{{m}}$ (${hm['30min']:.5f}$), $1\,\mathrm{{h}}$ (${hm['1h']:.5f}$), $7\,\mathrm{{d}}$ (${hm['7d']:.5f}$), $14\,\mathrm{{d}}$ (${hm['14d']:.5f}$), and $182\,\mathrm{{d}}$ (${hm['182d']:.5f}$); overnight homeostatic relaxation ${c2['7d_g_relaxation_pct']:.2f}\%$/${c2['182d_g_relaxation_pct']:.2f}\%$; 182\,d redistribution RMS $= {c3['182d_redistr_rms_intra_unified']:.5f}$; 5-parameter $M_5$ Jacobian full \textbf{{rank $= {jac5_rank}$}}, $\kappa = {jac5_cond:.2f} < 500$.
  \item \textbf{{Stage \texttt{{V8-E1}} (Blind Synthetic Nested Recovery):}} \textbf{{{e1['summary']['exact_nested_recovery']}}} exact nested recovery across $M_0\dots M_5$, \textbf{{{e1['summary']['null_false_alarms']}}} null false alarms, mean parameter $\mathrm{{MAE}} = {e1['summary']['mean_param_mae_all_8']:.4f} \le 0.05$, directed $\rho\ \mathrm{{MAE}} = {e1['summary']['mean_rho_mae_directed_m5']:.4f} \le 0.15$.
  \item \textbf{{Stage \texttt{{V8-E2}} (Five New External Pre-Intervention Adapters):}} Table~\ref{{tab:e2}} reports all 5/5 untouched external pre-intervention arms passing every static and stability gate with $0.0000$ PSD clipping.
\end{{enumerate}}

\begin{{table}}[H]
  \centering
  \caption{{Stage \texttt{{V8-E2}}: Five Newly Fitted Pre-Intervention Baseline MOU Adapters for Untouched External Cohorts.}}
  \label{{tab:e2}}
  \footnotesize
  \begin{{tabularx}}{{\textwidth}}{{@{{}}Y c c c c c c c c@{{}}}}
    \toprule
    \textbf{{External Cohort / Arm}} & \textbf{{Type}} & \textbf{{$n$}} & \textbf{{TR}} & \textbf{{$\mathrm{{FC}}_0\ r$}} & \textbf{{Homo.\ MAE}} & \textbf{{PSD Clip}} & \textbf{{$\max\mathrm{{Re}}\,\lambda(J_0)$}} & \textbf{{Gate}} \\
    \midrule
    {e2_rows_tex}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\begin{{figure}}[H]
  \centering
  \includegraphics[width=\textwidth]{{{_img("results/v8/report_figures/fig1_v8_gate_a_and_multiscale.png")}}}
  \caption{{\textbf{{Gate A Pre-Freeze Verification Suite.}} \textbf{{(A)}} Patch-1 reverse-mode adjoint VJP relative error ($\max = 4.02 \times 10^{{-8}}$). \textbf{{(B)}} Simultaneous 5-horizon non-degeneracy ($30\,\mathrm{{min}} \to 182\,\mathrm{{d}}$). \textbf{{(C)}} Blind synthetic recovery ($8/8$ exact nested identification, $0/6$ null false alarms, $\mathrm{{MAE}}=0.0255$).}}
  \label{{fig:gate_a}}
\end{{figure}}

% ============================================================================
% SECTION 8: GATE B CONFIRMATORY RESULTS (V8-E3, AUDIT 4 PERM NULL, V8-E4)
% ============================================================================
\section{{Gate B Confirmatory Results (\texttt{{V8-E3}}, Audit 4 Permutation Null \& \texttt{{V8-E4}})}}

\subsection{{Stage \texttt{{V8-E3}}: Nested Inversion Under Both EBIC Formulas \& $N_{{\mathrm{{perm}}}}=250$ Permutation Null}}
Tables~\ref{{tab:e3_j7}} and \ref{{tab:e3_j11}} report the locked Joint-7 and Joint-11 nested model inversions alongside \textbf{{both}} coded linear-penalty EBIC ($\Delta\mathrm{{EBIC}}_{{\mathrm{{cod}}}}$) and exact Chen \& Chen (2008) combinatorial EBIC ($\Delta\mathrm{{EBIC}}_{{\mathrm{{CC}}}}$). Because nonnegativity bounds \cite{{Self1987}} and nuisance unidentifiability under $H_0$ \cite{{Davies1987}} invalidate naive asymptotic Wilks $\chi^2$ null tails, Audit 4 performed \textbf{{$N_{{\mathrm{{perm}}}} = {p7['n_perm']}$ subject-cluster pre/post sign-flip permutations}}---flipping pre vs.\ post labels jointly per unique participant ID so repeated-measures dependence across multi-arm subjects (\texttt{{ds005598}} 2 paradigms, \texttt{{ds001927}} 3 sites) is strictly preserved---using a full-rank SVD (max rel.\ err $= {_sci(a4['manifold_verification']['max_svd_rel_err'])}$) convex trilinear $6\times 6\times 6$ ODE manifold with exact-ODE certification of observed optima and top-10 null draws (Table~\ref{{tab:perm_null}}).

\begin{{table}}[H]
  \centering
  \caption{{Stage \texttt{{V8-E3}} Primary Joint-7 Nested Inversion (\texttt{{LinResp}}, $v_{{\mathrm{{proj}}}} = {j7['projected_noise_var']:.2f}$, Unanimous Winner: \texttt{{{_tex(j7['winner_ebic'])}}}).}}
  \label{{tab:e3_j7}}
  \scriptsize
  \setlength{{\tabcolsep}}{{2.4pt}}
  \begin{{tabularx}}{{\textwidth}}{{@{{}}Y c c c c c c c c c c c@{{}}}}
    \toprule
    \textbf{{Model}} & $k$ & $\hat{{\eta}}$ & $\hat{{\alpha}}$ & $\hat{{\beta}}$ & $\hat{{\gamma}}$ & $\hat{{\rho}}$ & $\Delta\chi^2$ & $\Delta\mathrm{{BIC}}$ & $\Delta\mathrm{{EBIC}}_{{\mathrm{{cod}}}}$ & $\Delta\mathrm{{EBIC}}_{{\mathrm{{CC}}}}$ & $r^2_{{\mathrm{{proj}}}}$ \\
    \midrule
    {_e3_rows(j7, eb7)}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\begin{{table}}[H]
  \centering
  \caption{{Stage \texttt{{V8-E3}} Expanded Joint-11 Nested Inversion (\texttt{{LinResp}}, $v_{{\mathrm{{proj}}}} = {j11['projected_noise_var']:.2f}$, Unanimous Winner: \texttt{{{_tex(j11['winner_ebic'])}}}).}}
  \label{{tab:e3_j11}}
  \scriptsize
  \setlength{{\tabcolsep}}{{2.4pt}}
  \begin{{tabularx}}{{\textwidth}}{{@{{}}Y c c c c c c c c c c c@{{}}}}
    \toprule
    \textbf{{Model}} & $k$ & $\hat{{\eta}}$ & $\hat{{\alpha}}$ & $\hat{{\beta}}$ & $\hat{{\gamma}}$ & $\hat{{\rho}}$ & $\Delta\chi^2$ & $\Delta\mathrm{{BIC}}$ & $\Delta\mathrm{{EBIC}}_{{\mathrm{{cod}}}}$ & $\Delta\mathrm{{EBIC}}_{{\mathrm{{CC}}}}$ & $r^2_{{\mathrm{{proj}}}}$ \\
    \midrule
    {_e3_rows(j11, eb11)}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\begin{{table}}[H]
  \centering
  \caption{{Audit 4: Subject-Cluster Pre/Post Sign-Flip Permutation Null ($N_{{\mathrm{{perm}}}} = {p7['n_perm']}$, Constrained $(\eta,\alpha,\gamma)\ge 0$). Parentheses show zero-interpolation exact-ODE grid quantiles (95th/99th) and top-10 exact-ODE certified null maxima.}}
  \label{{tab:perm_null}}
  \scriptsize
  \setlength{{\tabcolsep}}{{2.6pt}}
  \begin{{tabularx}}{{\textwidth}}{{@{{}}Y c c c c c c c@{{}}}}
    \toprule
    \textbf{{Suite}} & \textbf{{Clusters / Rows}} & \textbf{{Locked Obs $M_3\,\Delta\chi^2$}} & \textbf{{Null Mean}} & \textbf{{95th (Grid)}} & \textbf{{99th (Grid)}} & \textbf{{Max (Exact-ODE)}} & \textbf{{Emp.\ $p$}} \\
    \midrule
    {perm_rows_tex}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\begin{{resultbox}}{{Calibrated Pooled Discovery Verdict (\texttt{{V8-E3}} + Audit 4)}}
\footnotesize
\begin{{itemize}}
  \setlength{{\itemsep}}{{1.5pt}}\setlength{{\parsep}}{{0pt}}
  \item \textbf{{Unanimous Parsimony Under Both EBIC Formulas:}} \texttt{{M3\_STC\_Core}} ($\eta,\alpha,\gamma$) wins BIC, coded EBIC ($+{eb7['models']['M3_STC_Core']['delta_ebic_coded']:.2f}$ J7 / $+{eb11['models']['M3_STC_Core']['delta_ebic_coded']:.2f}$ J11), and exact Chen--Chen (2008) EBIC ($+{eb7['models']['M3_STC_Core']['delta_ebic_chen_chen_2008']:.2f}$ J7 / $+{eb11['models']['M3_STC_Core']['delta_ebic_chen_chen_2008']:.2f}$ J11), as well as Direct Drive Diagnostic \#1 ($\Delta\chi^2 = +{d7['models']['M3_STC_Core']['delta_chi2_vs_null']:.2f}$ J7, $+{d11['models']['M3_STC_Core']['delta_chi2_vs_null']:.2f}$ J11).
  \item \textbf{{Boundary-Calibrated Permutation Significance:}} Empirical subject-cluster null 99th percentiles ($M_3\,\Delta\chi^2 = {p7['M3_null_distribution']['q99']:.2f}$ J7, ${p11['M3_null_distribution']['q99']:.2f}$ J11) and exact-ODE certified null maxima (${p7['top10_exact_ode_certification']['exact_ode_max_null_dchi2']:.2f}$ J7, ${p11['top10_exact_ode_certification']['exact_ode_max_null_dchi2']:.2f}$ J11) confirm that the pooled multi-cohort fit is far above boundary/nuisance-parameter null inflation (\textbf{{0/{p7['n_perm']} null exceedances; empirical $p = {p7['M3_null_distribution']['empirical_p_value']:.4f}$}} on both Joint-7 and Joint-11).
  \item \textbf{{Bootstrap Support \& Parsimony on $(\beta, \rho)$:}} $1{{,}}000\times$ subject-cluster bootstrap 95\% CIs are bounded away from zero on $\eta \in [{j11['bootstrap_ci_95']['eta'][0]:.3f}, {j11['bootstrap_ci_95']['eta'][1]:.3f}]$, $\alpha \in [{j11['bootstrap_ci_95']['alpha'][0]:.3f}, {j11['bootstrap_ci_95']['alpha'][1]:.3f}]$, and $\gamma \in [{j11['bootstrap_ci_95']['gamma'][0]:.3f}, {j11['bootstrap_ci_95']['gamma'][1]:.3f}]$ (100\% support), while Oja $\beta$ and directed $\rho$ add $\Delta\chi^2 = 0.00$ on pooled resting-state objectives.
\end{{itemize}}
\end{{resultbox}}

\begin{{figure}}[H]
  \centering
  \includegraphics[width=\textwidth]{{{_img("results/v8/report_figures/fig3_v8_e3_nested_hierarchy.png")}}}
  \caption{{\textbf{{Stage \texttt{{V8-E3}} Nested Cascade Model Selection Hierarchy and $1{{,}}000\times$ Bootstrap Uncertainty.}} $\Delta\chi^2$ plateaus sharply at \texttt{{M3\_STC\_Core}} on both Joint-7 and Joint-11, corroborated by both EBIC formulas and the $N_{{\mathrm{{perm}}}}=250$ subject-cluster permutation null (Table~\ref{{tab:perm_null}}).}}
  \label{{fig:e3_nested}}
\end{{figure}}

\subsection{{Stage \texttt{{V8-E4}}: Reconciled LOIO Cross-Paradigm Transfer, Six Human Controls \& Sleep Boundary}}
Table~\ref{{tab:e4_loio}} reports exhaustive 11-fold Leave-One-Intervention-Out (LOIO) zero-shot generalization, reconciled to the exact digit by Audit 1.

\begin{{table}}[H]
  \centering
  \caption{{Stage \texttt{{V8-E4}}: 11-Fold Leave-One-Intervention-Out (LOIO) Zero-Shot Cross-Paradigm Generalization (Reconciled).}}
  \label{{tab:e4_loio}}
  \scriptsize
  \begin{{tabularx}}{{\textwidth}}{{@{{}}Y c c c c c c@{{}}}}
    \toprule
    \textbf{{Held-Out Cohort (11-Fold LOIO)}} & \textbf{{Fold Win}} & \textbf{{$M_5$ WB MSE Gain}} & \textbf{{$M_5$ Tgt MSE Gain}} & \textbf{{$M_4$ Tgt MSE Gain}} & \textbf{{$M_5$ Redistr.}} & \textbf{{$M_5$ Cos}} \\
    \midrule
    {loio_rows_tex}
    \midrule
    \textbf{{11-Fold LOIO Exact Counts}} & --- & \textbf{{{rec_j11_m5['wb_mse_pass']}/11}} (med $+{rec_j11_m5['median_wb_mse_pct_gain']:.2f}\%$) & \textbf{{{rec_j11_m5['tgt_mse_pass']}/11}} (med $+{rec_j11_m5['median_tgt_mse_pct_gain']:.2f}\%$) & \textbf{{{rec_j11_m4['tgt_mse_pass']}/11}} (med $+{rec_j11_m4['median_tgt_mse_pct_gain']:.2f}\%$) & \textbf{{{rec_j11_m5['redistr_pass']}/11}} & \textbf{{{rec_j11_m5['pos_cos_wb']}/11}} ($>0$) \\
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\textbf{{Exact Table 10 Reconciliation \& Modest-Effect Calibration:}} Replacing Rev 1's ambiguous ``10/11 spatial wins'' wording, exact 11-fold LOIO counts are: for \textbf{{$M_4$}}, WB MSE $= {rec_j11_m4['wb_mse_pass']}/11$ (median $+{rec_j11_m4['median_wb_mse_pct_gain']:.2f}\%$), Tgt MSE $= {rec_j11_m4['tgt_mse_pass']}/11$ (median $+{rec_j11_m4['median_tgt_mse_pct_gain']:.2f}\%$), Redistr.\ $= {rec_j11_m4['redistr_pass']}/11$, positive WB cosines $= {rec_j11_m4['pos_cos_wb']}/11$ (median $+{rec_j11_m4['median_cos_wb']:.4f}$), and composite union $(\text{{WB}}\cup\text{{Tgt}}\cup\text{{Redistr}}) = {rec_j11_m4['union_wb_or_tgt_or_redistr']}/11$; for \textbf{{$M_5$}}, WB $= {rec_j11_m5['wb_mse_pass']}/11$, Tgt $= {rec_j11_m5['tgt_mse_pass']}/11$ (median $+{rec_j11_m5['median_tgt_mse_pct_gain']:.2f}\%$), Redistr.\ $= {rec_j11_m5['redistr_pass']}/11$, positive WB cosines $= {rec_j11_m5['pos_cos_wb']}/11$, union $= {rec_j11_m5['union_wb_or_tgt_or_redistr']}/11$; for the fold-level \textbf{{EBIC winner}}, WB $= {rec_j11_win['wb_mse_pass']}/11$ (median $+{rec_j11_win['median_wb_mse_pct_gain']:.2f}\%$), Tgt $= {rec_j11_win['tgt_mse_pass']}/11$ (median $+{rec_j11_win['median_tgt_mse_pct_gain']:.2f}\%$), Redistr.\ $= {rec_j11_win['redistr_pass']}/11$, union $= {rec_j11_win['union_wb_or_tgt_or_redistr']}/11$. In 7-fold LOIO, the EBIC winner beats null on ${rec_j7_win['tgt_mse_pass']}/7$ Tgt, ${rec_j7_win['redistr_pass']}/7$ Redistr., and ${rec_j7_win['wb_mse_pass']}/7$ WB. Two caveats must be stated plainly: (i) \textbf{{absolute LOIO MSE improvements are modest}} (typically $+0.1\%$ to $+3\%$ outside casting), and (ii) \textbf{{the 26-week \texttt{{ds007022\_training}} holdout fails sharply}} ($-62\%$ WB / $-124\%$ Tgt) because holding out the sole multi-month cohort leaves long-horizon $(\eta,\alpha)$ saturation unconstrained at 182 days.

\begin{{table}}[H]
  \centering
  \caption{{Stage \texttt{{V8-E4}}: Six Independent Real Human Sanity \& Double-Blind Sham Controls ($n = {e4['summary']['controls_total_subjects']}$, \textbf{{0/6}} False Alarms).}}
  \label{{tab:e4_controls}}
  \scriptsize
  \begin{{tabularx}}{{\textwidth}}{{@{{}}Y c c c c c c@{{}}}}
    \toprule
    \textbf{{Independent Human Control / Sham Cohort}} & \textbf{{$n$}} & \textbf{{EBIC Winner}} & \textbf{{BIC Winner}} & \textbf{{$M_1\ \Delta\chi^2$}} & \textbf{{$M_5\ \Delta\chi^2$}} & \textbf{{Synaptic FA}} \\
    \midrule
    {ctrl_rows_tex}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\textbf{{Control Specificity \& Partial Sleep Restriction Boundary:}} Across all \textbf{{6 independent human control/sham arms ($n=122$)}}, V8 produces \textbf{{0/6}} synaptic and \textbf{{0/6}} total false alarms (contextualized against single-arm active power in Section~\ref{{sec:audit3}}). On the \textbf{{3-hour partial sleep restriction}} crossover cohort (\texttt{{ds000201}}, $n=78$ \cite{{Nilsonne2017}}), zero-shot V8 strongly improves regional ALFF variance prediction (\textbf{{{sb_alff_gain:+.1f}\%}} at coded 24\,h; \textbf{{{sb_sens['corrected_alff_mse_pct_gain']:+.1f}\%}} at corrected 3\,h) while diverging on whole-brain $\mathrm{{FC}}_0$ ($-235.3\%$ coded / $-164.5\%$ corrected, $\cos = -0.344$), demarcating global ascending arousal from focal Hebbian wiring.

\begin{{figure}}[H]
  \centering
  \includegraphics[width=0.98\textwidth]{{{_img("results/v8/report_figures/fig5_v8_e4_six_controls_and_sleep.png")}}}
  \caption{{\textbf{{Stage \texttt{{V8-E4}} Six Human Controls ($n=122$) and Partial Sleep Restriction Boundary ($n=78$).}} All six controls remain strictly below EBIC selection thresholds ($0/6$ FA). On \texttt{{ds000201}} (3\,h partial sleep restriction; coded 24\,h in frozen run, sensitivity-verified at 3\,h in Table~\ref{{tab:protocol_sens}}), homeostatic ALFF improves by $+59.2\%$ ($+55.9\%$ at 3\,h) while whole-brain $\mathrm{{FC}}_0$ diverges.}}
  \label{{fig:e4_controls}}
\end{{figure}}

% ============================================================================
% SECTION 9: EXTERNAL VALIDATION, ROBUSTNESS & PEER-REVIEW AUDITS 3 & 5
% ============================================================================
\section{{External Validation, Parcellation Robustness \& Peer-Review Audits (Audits 3 \& 5)}}

\subsection{{Stage \texttt{{V8-E5}}: Untouched External Validation Triad (Honest Non-Replication on Targets)}}
Freezing all parameters from \texttt{{V8-E3}} with zero refitting, we evaluated V8 alongside frozen V6 Open-Loop BCM and frozen V7 Single-Rate $M_4$ on three newly ingested untouched cohorts (\texttt{{ds003037}}, \texttt{{ds001408}}, \texttt{{ds004021}}; Table~\ref{{tab:e5_triad}}). On the three primary active arms, V8 beats frozen null on \textbf{{{tri_s['wb_beats']}}} whole-brain MSEs, \textbf{{{tri_s['alff_beats']}}} ALFF MSEs, and \textbf{{{tri_s['pos_cos_wb']}}} positive whole-brain cosines, \textbf{{but fails $0/3$ on untouched external targeted-circuit MSEs}} (dissected alongside Active$-$Sham DiD below and in Section~\ref{{sec:boundaries}}).

\begin{{table}}[H]
  \centering
  \caption{{Stage \texttt{{V8-E5}}: Strictly Zero-Shot Evaluation on Untouched External Triad (V8 J11-$M_5$ vs.\ V7 $M_4$ vs.\ V6 Open-Loop).}}
  \label{{tab:e5_triad}}
  \scriptsize
  \begin{{tabularx}}{{\textwidth}}{{@{{}}Y c c c c c c c c@{{}}}}
    \toprule
    \textbf{{Untouched External Arm}} & \textbf{{$n$}} & \textbf{{V8 WB Gain}} & \textbf{{V8 Tgt}} & \textbf{{V8 Red}} & \textbf{{V8 ALFF}} & \textbf{{V8 Cos}} & \textbf{{V7 Tgt}} & \textbf{{V6 Tgt}} \\
    \midrule
    {e5_rows_tex}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\subsection{{Parcellation-Resolution Robustness Check (100-Parcel Coarse Atlas)}}
Aggregating raw 200-parcel BOLD onto an anatomically contiguous, homotopically paired \textbf{{100-parcel Yeo-7 atlas}} ($50\,\mathrm{{LH}}+50\,\mathrm{{RH}}$) confirms that baseline twins pass \textbf{{4/4}} ($\min r = {pr['summary']['min_coarse100_fc0_r']:.4f}$, $0.0000$ PSD clip), \texttt{{ds006693}} sham maintains $0$ FA, and both \texttt{{ds002766}} casting (${pr_cast['wb_mse_pct_gain']:+.2f}\%$ WB) and \texttt{{ds006693}} aOFC cTBS (${pr_aofc['tgt_mse_pct_gain']:+.2f}\%$ Tgt) preserve macroscopic directionality (Table~\ref{{tab:parcellation}}).

\begin{{table}}[htbp]
  \centering
  \caption{{Phase 4.2 Parcellation-Resolution Robustness Check (100-Parcel Coarse Yeo-7 Homotopic Aggregation).}}
  \label{{tab:parcellation}}
  \footnotesize
  \begin{{tabularx}}{{\textwidth}}{{@{{}}l c c c Y@{{}}}}
    \toprule
    \textbf{{Cohort (100-Parcel Atlas)}} & \textbf{{$\mathrm{{FC}}_0\ r$}} & \textbf{{Homo.\ MAE}} & \textbf{{PSD Clip}} & \textbf{{Zero-Shot V8 Performance / Sham Specificity}} \\
    \midrule
    {pr_rows_tex}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\subsection{{Out-of-Sample Clinical \& Behavioral Linkage (Deterministic Audit Catch)}}
\label{{sec:integrity_catch}}
On \texttt{{ds008064}} TRD patients ($n={madrs['n_patients']}$, zero-shot Joint-7 $M_5$), predicted target rewiring vs.\ MADRS drop yields Pearson $r = {madrs['pearson_r_vs_madrs_drop']:.4f}$ ($p = {madrs['pearson_p_value']:.4f}$) and Spearman $\rho = {madrs['spearman_rho_vs_madrs_drop']:.4f}$ ($p = {madrs['spearman_p_value']:.4f}$), a non-significant negative trend at $n=15$. On \texttt{{ds005598}} ($n={ds5598_rew['n_subjects']}$, LOIO), reward motor learning shows a marginal trend ($r = {ds5598_rew['pearson_r_pred_rewiring_vs_error_drop']:.4f}$, $p = {ds5598_rew['pearson_p_value']:.4f}$) while visuomotor rotation is null ($r = {ds5598_rot['pearson_r_pred_rewiring_vs_error_drop']:.4f}$, $p = {ds5598_rot['pearson_p_value']:.4f}$). \emph{{Integrity Catch:}} During Tier-3 consolidation we caught and permanently fixed a CPython \texttt{{id(baseline)}} GC cache-aliasing bug that made the earlier \texttt{{ds008064}} Spearman $p=0.0308$ non-deterministic (zero impact on \texttt{{V8-E0..E4}}, \texttt{{V8-E5}} triad, \texttt{{Suite A}}, or \texttt{{Parcellation}}).

\subsection{{Audit 3 (Part 1): Single-Arm Statistical Power Check Across All 11 Active Arms}}
\label{{sec:audit3}}
To contextualize our $0/6$ control/sham false-alarm rate honestly against single-arm statistical power, Audit 3 ran all \textbf{{11 individual active arms}} separately through the \emph{{exact same}} \texttt{{M0..M5}} inversion and EBIC/BIC gate used for the 6 control arms (Table~\ref{{tab:audit3_power}}).

\begin{{table}}[H]
  \centering
  \caption{{Audit 3 (Part 1): Single-Arm Power Check Across All 11 Individual Active Arms (Exact Same \texttt{{M0..M5}} Gate as Controls).}}
  \label{{tab:audit3_power}}
  \scriptsize
  \setlength{{\tabcolsep}}{{2.4pt}}
  \begin{{tabularx}}{{\textwidth}}{{@{{}}Y c c c c c c c c@{{}}}}
    \toprule
    \textbf{{Active Arm (Run Individually)}} & \textbf{{$n$}} & \textbf{{$v_{{\mathrm{{proj}}}}$}} & \textbf{{$M_1\,\Delta\chi^2$}} & \textbf{{$M_3\,\Delta\chi^2$}} & \textbf{{$M_5\,\Delta\chi^2$}} & \textbf{{$M_3\,\Delta\mathrm{{BIC}}$}} & \textbf{{$M_3\,\Delta\mathrm{{EBIC}}$ (Cod/CC)}} & \textbf{{Win (Cod/CC)}} \\
    \midrule
    {a3_pow_rows_tex}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\textbf{{Honest Power Interpretation:}} Evaluated in isolation under the strict EBIC gate, only \textbf{{{a3['single_arm_power_summary']['clears_ebic_coded_synaptic']}}} active arms clear the coded EBIC synaptic gate (\textbf{{{a3['single_arm_power_summary']['clears_ebic_chen_chen_synaptic']}}} under exact Chen--Chen EBIC; \textbf{{{a3['single_arm_power_summary']['clears_ebic_coded_any']}}} including $M_1$). Single resting-state cohorts have high projected noise variance ($v_{{\mathrm{{proj}}}}$) and limited horizon leverage, demonstrating transparently that \texttt{{M3\_STC\_Core}}'s strong Joint-7/Joint-11 detection ($\Delta\chi^2 = +47.10/+38.26$, perm $p = {p7['M3_null_distribution']['empirical_p_value']:.4f}$) relies on \textbf{{cross-horizon multi-cohort pooling}}, and that $0/6$ single-arm control false alarms reflects both genuine specificity \emph{{and}} a conservative single-arm selection threshold.

\subsection{{Audit 3 (Part 2): Active-Minus-Sham DiD \& Mathematical Diagnosis of the Sham WB-MSE Paradox}}
Table~\ref{{tab:audit3_did}} evaluates frozen \texttt{{J11 M3\_STC\_Core}} directly against empirical \textbf{{Active minus Sham}} Difference-in-Differences ($\Delta\mathrm{{FC}}_{{\mathrm{{active}}}} - \Delta\mathrm{{FC}}_{{\mathrm{{sham}}}}$) across all three double-blind RCTs, and decomposes the whole-brain MSE inner product $\langle y, \hat{{y}}\rangle$ into (i) global mean offset + linear baseline-$\mathrm{{FC}}_0$ regression-to-the-mean (RTM) vs.\ (ii) orthogonal circuit-specific residual alignment.

\begin{{table}}[H]
  \centering
  \caption{{Audit 3 (Part 2): Active-Minus-Sham DiD Specificity \& Mathematical RTM Decomposition of the Sham WB-MSE Paradox.}}
  \label{{tab:audit3_did}}
  \scriptsize
  \setlength{{\tabcolsep}}{{2.4pt}}
  \begin{{tabularx}}{{\textwidth}}{{@{{}}Y c c c c c c c@{{}}}}
    \toprule
    \textbf{{Double-Blind RCT Comparison}} & \textbf{{$n_{{\mathrm{{a}}}}/n_{{\mathrm{{s}}}}$}} & \textbf{{DiD WB}} & \textbf{{DiD Tgt}} & \textbf{{DiD Cos}} & \textbf{{Alone WB (A/S)}} & \textbf{{Sham RTM Share}} & \textbf{{Resid.\ Cos (A/S)}} \\
    \midrule
    {a3_did_rows_tex}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\textbf{{Resolution of the Sham WB-MSE Paradox (\texttt{{ds003037}} \& \texttt{{ds001408}}):}} Why did applying the active plasticity predictor improve raw WB MSE more on sham than on active in \texttt{{ds003037}} ($+0.30\%$ vs.\ $+0.10\%$) and \texttt{{ds001408}} ($+1.11\%$ vs.\ $+0.49\%$)? Table~\ref{{tab:audit3_did}} exposes the exact mechanism: on both parallel-group sham arms, \textbf{{70.0\%--90.7\% of sham's entire whole-brain alignment $\langle y, \hat{{y}}\rangle$ came from nonspecific global mean drift and baseline-$\mathrm{{FC}}_0$ RTM}} (leaving near-zero residual specific cosine: $+0.012$ on \texttt{{ds003037}} sham and $+0.039$ on \texttt{{ds001408}} sham), whereas both active arms exhibited substantially larger \emph{{residual specific spatial alignment}} ($+0.165$ and $+0.069$). Nonetheless, because independent parallel groups carry large opposite or mismatched global baseline offsets, \textbf{{V8 fails raw Active$-$Sham DiD on both untouched parallel-group RCTs}} (\texttt{{ds003037}} and \texttt{{ds001408}}), while \textbf{{succeeding strongly on the within-subject crossover RCT \texttt{{ds006693}}}} (where subtracting matched sham cancels shared session drift, $r_{{\mathrm{{act,shm}}}} = 0.71\text{{--}}0.79$, yielding Targeted DiD MSE gains of \textbf{{$+5.60\%$}} on aOFC and \textbf{{$+5.24\%$}} on pOFC, plus $+4.14\%$ WB DiD on pOFC).

\subsection{{Audit 5: Participant Baseline-Swap Personalization Test ($n = 211$, 8 Active Arms)}}
To test whether individual single-scan baseline twins ($J_{{0,s}}, L_{{0,s}}$) genuinely personalize post-intervention $\Delta\mathrm{{FC}}_0$ predictions beyond group topology, Audit 5 compared each participant's empirical $\Delta\mathrm{{FC}}_{{0,s}}$ against (1) \textbf{{Own Baseline Twin}}, (2) \textbf{{Swapped Baseline Twins}} (mean across all $s' \ne s$ in the same arm, $10{{,}}000\times$ paired permutation test), and (3) the \textbf{{Group-Average Twin}} under frozen \texttt{{J11 M3\_STC\_Core}} (Table~\ref{{tab:audit5_swap}}).

\begin{{table}}[H]
  \centering
  \caption{{Audit 5: Participant Baseline-Swap Personalization Test ($n = 211$ Subject-Arm Pairs, Frozen \texttt{{J11 M3\_STC\_Core}}). Negative Own$-$Swap Diff ($<0$) and Higher Cosine Favor Own Twin.}}
  \label{{tab:audit5_swap}}
  \scriptsize
  \setlength{{\tabcolsep}}{{2.0pt}}
  \begin{{tabularx}}{{\textwidth}}{{@{{}}Y c c c c c c@{{}}}}
    \toprule
    \textbf{{Active Arm}} & \textbf{{$n$}} & \textbf{{WB Diff ($p$)}} & \textbf{{Tgt Diff ($p$)}} & \textbf{{WB Cos (Own/Swp/Grp)}} & \textbf{{Own$<$Swp}} & \textbf{{Cos $p$}} \\
    \midrule
    {a5_rows_tex}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\begin{{warnbox}}{{Transparent Null/Negative Finding: Single-Scan Baseline-Swap Personalization Fails Pooled Overall}}
\footnotesize
Pooled across all $n = {p5['n_subject_arm_observations']}$ subject-arm pairs, \textbf{{individual single-scan Own Baseline Twins perform significantly worse than both Swapped Twins and Group-Average Twins}} (WB MSE diff $= {p5['wb_mse_own_vs_swapped']['mean_diff_own_minus_ref']:+.2e}$, own better on only ${100*p5['wb_mse_own_vs_swapped']['own_better_frac']:.1f}\%$; WB cosine own ${p5['cos_wb_own_vs_swapped']['mean_own']:+.3f}$ vs.\ swapped ${p5['cos_wb_own_vs_swapped']['mean_ref']:+.3f}$ and group ${p5['cos_wb_own_vs_group']['mean_ref']:+.3f}$, Wilcoxon $p < 0.0001$). \textbf{{Exact Mechanistic Cause:}} Positive personalization appears on only \textbf{{2/8 focal neuromodulation arms}}---\texttt{{ds008064}} TRD rTMS (WB $p=0.024$, Tgt $p=0.008$, Cos $+0.110$ vs.\ $+0.017$, $p=0.001$) and \texttt{{ds006693\_aOFC}} cTBS (Tgt $p=0.0001$, 90.5\% own better). On the remaining 6/8 arms---especially single-scan positive-potentiation tasks (\texttt{{ds005598}}, \texttt{{ds004021}}, \texttt{{ds001408}})---multiplicative potentiation ($W_t = R_t \odot W_0$ with $R_t > 1$) scales up single-scan baseline estimation error $+\epsilon_s$, directly anti-correlating with empirical post-minus-pre regression to the mean ($-\epsilon_s$) and yielding strongly negative own-twin cosines ($-0.05$ to $-0.22$). Thus, while continuous-time baseline twins excel at \emph{{cross-session fingerprinting}} (98.6\%), \textbf{{individualized single-scan plasticity forecasting requires multi-scan denoised baselines (or empirical-Bayes shrinkage toward group priors) before clinical personalization is viable}}.
\end{{warnbox}}

\begin{{figure}}[H]
  \centering
  \includegraphics[width=0.98\textwidth]{{{_img("results/master_figures/fig_master_3_untouched_external_and_progression.png")}}}
  \caption{{\textbf{{Untouched External Triad, 100-Parcel Resolution Robustness \& Verified V3$\to$V8 Progression.}} Summary of V8-E5 external benchmarks, \texttt{{ds004021}} two-day tag vs.\ structural trace separation, 100-parcel coarse baselines, and corpus growth.}}
  \label{{fig:master3}}
\end{{figure}}

% ============================================================================
% SECTION 10: FORENSIC DISCUSSION, EMPIRICAL BOUNDARIES & FUTURE DIRECTIONS
% ============================================================================
\clearpage
\section{{Forensic Discussion, Empirical Boundaries \& Future Roadmap}}
\label{{sec:boundaries}}

\subsection{{Calibrated Interpretation of the STC-Inspired Macroscopic Discovery}}
Taken together across both pre-registered confirmatory stages and five read-only peer-review audits, Brain Rewire V8 supports a disciplined, tightly scoped claim:
\begin{{enumerate}}
  \item \textbf{{What Is Firmly Supported:}} A 3-parameter \textbf{{STC-inspired macroscopic two-timescale cascade model}} (\texttt{{M3\_STC\_Core}}: fast labile BCM-like tag $\eta$, slow structural capture $\alpha$, fast homeostatic gain scaling $\gamma$) fits pooled multi-horizon human functional connectivity reorganization across $20\,\mathrm{{min}} \to 26\,\mathrm{{weeks}}$ cleanly under both coded and Chen--Chen (2008) EBIC, survives $N_{{\mathrm{{perm}}}}=250$ subject-cluster permutation calibration accounting for boundary/nuisance-parameter effects ($p = {p7['M3_null_distribution']['empirical_p_value']:.4f}$ on both Joint-7 and Joint-11), exhibits zero false alarms across all $6/6$ real human control/sham arms ($n=122$), preserves macro directionality at half cortical resolution (100 parcels), and succeeds on within-subject crossover Active$-$Sham Targeted DiD (\texttt{{ds006693}}, $+5.60\%$/$+5.24\%$).
  \item \textbf{{Why Oja $\beta$ and Directed $\rho$ Are Weakly Identifiable in Resting BOLD:}} Resting fMRI hemodynamic smoothing ($\mathrm{{TR}} \ge 1.1\,\mathrm{{s}}$) attenuates directed lag-1 asymmetry relative to zero-lag $\mathrm{{FC}}_0$; thus while the synthetic 5-parameter Jacobian is full rank ($\kappa = 12.03$), empirical resting BOLD noise leaves $\rho$ centered near symmetry ($0.50$) and $\beta$ redundant with structural decay $\tau_c$.
\end{{enumerate}}

\subsection{{Six Concrete Empirical Generalization Boundaries}}
Our pre-registered external evaluations (\texttt{{V8-E4}}, \texttt{{V8-E5}}) and read-only audits establish six clear boundaries where the current macroscopic model fails or hits noise limits:
\begin{{enumerate}}
  \item \textbf{{Modest LOIO Effect Sizes \& 26-Week Holdout Failure (\texttt{{ds007022}}):}} Across 11-fold LOIO, median MSE gains are small ($+0.66\%$ WB, $+0.82\%$ Tgt for $M_4$), and holding out the sole 26-week training dataset causes severe extrapolation overshoot ($-62\%$ WB / $-124\%$ Tgt), demonstrating that long-horizon anchoring is required to constrain $\tau_c$ consolidation saturation.
  \item \textbf{{Single-Arm Power Limits (Audit 3):}} Only {a3['single_arm_power_summary']['clears_ebic_coded_synaptic']} active arms clear the coded EBIC synaptic gate individually ({a3['single_arm_power_summary']['clears_ebic_chen_chen_synaptic']} Chen--Chen), confirming that detection power derives primarily from multi-horizon pooling.
  \item \textbf{{Untouched External Target Non-Replication \& Parallel-Group DiD Failure (\texttt{{V8-E5}} + Audit 3):}} Targeted-circuit MSEs miss $0/3$ on untouched external cohorts (\texttt{{ds004021}} task-negative post-adaptation decorrelation; \texttt{{ds003037}} clinical CUD baseline hyperconnectivity normalization; \texttt{{ds001408}} negative debiased target excess variance below the $n=26$ noise floor), and raw Active$-$Sham DiD fails on both untouched parallel-group RCTs due to large inter-group global mean offsets.
  \item \textbf{{Single-Scan Baseline-Swap Personalization Failure (Audit 5):}} Across $n=211$ subject-arm observations, single-scan own baseline twins underperform swapped/group baselines on 6/8 arms because multiplicative potentiation ($R_t \odot W_0$) amplifies baseline scan noise $+\epsilon_s$ against empirical RTM $-\epsilon_s$ (succeeding only on \texttt{{ds008064}} and \texttt{{ds006693\_aOFC}}).
  \item \textbf{{Drive Amplitude Heterogeneity \& Protocol Coding Sensitivity (Audit 1):}} Drive magnitudes varied across cohorts ($|\mathrm{{amp}}| \in [0.25, 0.65]$) with two code-vs-dict mismatches; future prospective benchmarks should standardize drive scaling from physical electric-field / behavioral dose metrics.
  \item \textbf{{Global Neuromodulatory Arousal (\texttt{{ds000201}}):}} 3-hour partial sleep restriction shifts brainstem neuromodulatory tone rather than localized Hebbian synapses, producing strong homeostatic ALFF improvement ($+55.9\%$ at 3\,h / $+59.2\%$ at 24\,h) alongside global $\mathrm{{FC}}_0$ mismatch.
\end{{enumerate}}

\subsection{{Future Directions}}
Four direct engineering and scientific upgrades follow from these six boundaries: (1) empirical-Bayes shrinkage of single-subject baseline twins toward population priors (or multi-run baseline averaging) to eliminate Audit 5's multiplicative-noise vs.\ RTM penalty before attempting individualized clinical targeting; (2) replacing heuristic cohort-specific drive amplitudes with physics-based subject-specific finite-element TMS electric-field (SimNIBS) projections and measured behavioral dose; (3) incorporating explicit global arousal/neuromodulatory state variables and pathological baseline deviation ($\theta_{{M,0}} \ne \mathbf{{1}}$) for clinical cohorts; and (4) pairing the continuous MOU bridge with ultrafast sub-second fMRI ($\mathrm{{TR}} \le 0.3\,\mathrm{{s}}$) or concurrent EEG--fMRI to identify directed plasticity $\rho$.

% ============================================================================
% SECTION 11: SOFTWARE ARCHITECTURE, VERIFICATION & REPRODUCIBILITY
% ============================================================================
\section{{Clean Software Architecture, 0.0\,ULP Verification \& Reproducibility}}

To make every equation auditable without historical V3--V7 research scaffolding, we consolidated the codebase in \texttt{{brain-rewire-clean}} (branch \texttt{{main}}, tag \texttt{{v8.0-clean}}), keeping the historical \texttt{{brain-rewire-isef}} archive untouched byte-for-byte:
\begin{{itemize}}
  \item \textbf{{81.5\% Core Codebase Reduction:}} Core package reduced from \texttt{{119}} files / \texttt{{49,445}} lines to \textbf{{21 core Python files / 9,167 lines}} (zero PyTorch, JAX, or nibabel dependencies), plus 6 strictly read-only Rev 2 audit modules isolated under \texttt{{src/brain\_rewire/audits/}} outputting strictly to \texttt{{results/v8\_audit/}}.
  \item \textbf{{0.0\,ULP Bit-Exact Oracle \& Freeze Integrity:}} Verified \texttt{{np.array\_equal == True}} across all 13 core float64 arrays, exact canonical SHA-256 identity across \texttt{{V8-E1..E5}}, \texttt{{Suite A}}, and \texttt{{Parcellation}}, \texttt{{11/11}} \texttt{{pytest -v}} passing before and after every audit, and all 8 SHA-256 hashes in \texttt{{FREEZE\_LOG\_V8\_CLEAN.md}} (Table~\ref{{tab:sha256}}) 100\% unmodified.
\end{{itemize}}

\begin{{table}}[H]
  \centering
  \caption{{Cryptographic SHA-256 Lock Table Sealed in \texttt{{FREEZE\_LOG\_V8\_CLEAN.md}} (All 8 Core Modules Verified Unmodified).}}
  \label{{tab:sha256}}
  \scriptsize
  \begin{{tabularx}}{{\textwidth}}{{@{{}}Y l@{{}}}}
    \toprule
    \textbf{{Locked Clean Source File}} & \textbf{{SHA-256 Digest}} \\
    \midrule
    {sha_rows}
    \bottomrule
  \end{{tabularx}}
\end{{table}}

\subsection{{Quick-Start Reproduction Commands}}
\begin{{lstlisting}}[language=bash]
# 1. Verify environment, invariants, VJP, GC-aliasing guard & freeze lock (~10 s)
set PYTHONPATH=src & set CUDA_VISIBLE_DEVICES= & set OPENBLAS_NUM_THREADS=1
python -m pytest -v

# 2. Reproduce Gate A / Gate B / Suite A / Parcellation
python -m brain_rewire.experiments.gate_a --stage all --workers 16
python -m brain_rewire.experiments.gate_b --stage e5
python -m brain_rewire.benchmarks.suite_a --workers 16
python -m brain_rewire.benchmarks.parcellation

# 3. Reproduce all 5 Read-Only Peer-Review Audits, Audit Report & this Rev 2 PDF
python -m brain_rewire.audits.audit_provenance
python -m brain_rewire.audits.audit_suite_a_opponents
python -m brain_rewire.audits.audit_power_and_sham
python -m brain_rewire.audits.audit_permutation_null --n-perm 250 --workers 22
python -m brain_rewire.audits.audit_baseline_swap
python -m brain_rewire.audits.build_audit_report
python scripts/build_technical_monograph_pdf.py
\end{{lstlisting}}

% ============================================================================
% REFERENCES
% ============================================================================
\begin{{thebibliography}}{{99}}
\footnotesize
\setlength{{\itemsep}}{{2.2pt}}

\bibitem{{Newbold2020}}
Newbold, D.~J., Laumann, T.~O., Hoyt, C.~R., et~al. (2020). Plasticity and spontaneous activity pulses in disused human brain circuits. \textit{{Neuron}}, 107(3), 580--589.e6.

\bibitem{{Gordon2017}}
Gordon, E.~M., Laumann, T.~O., Gilmore, A.~W., et~al. (2017). Precision functional mapping of individual human brains. \textit{{Neuron}}, 95(4), 791--807.e7.

\bibitem{{Gilson2016}}
Gilson, M., Moreno-Bote, R., Ponce-Alvarez, A., Ritter, P., \& Deco, G. (2016). Estimation of directed effective connectivity from fMRI functional connectivity hints at asymmetries of cortical connectome. \textit{{PLoS Computational Biology}}, 12(3), e1004762.

\bibitem{{Gilson2018}}
Gilson, M., Deco, G., Friston, K.~J., Hagmann, P., Mantini, D., Betti, V., Romani, G.~L., \& Corbetta, M. (2018). Effective connectivity inferred from fMRI transition dynamics during movie viewing points to a balanced reconfiguration of cortical interactions. \textit{{NeuroImage}}, 180, 534--546.

\bibitem{{Gilson2020}}
Gilson, M., Zamora-L\'opez, G., Pallar\'es, V., et~al. (2020). Model-based whole-brain effective connectivity to study distributed cognition in health and disease. \textit{{Network Neuroscience}}, 4(2), 338--373.

\bibitem{{Singh2020}}
Singh, M.~F., Braver, T.~S., Cole, M.~W., \& Ching, S. (2020). Estimation and validation of individualized dynamic brain models with resting state fMRI. \textit{{NeuroImage}}, 221, 117046.

\bibitem{{Ledoit2004}}
Ledoit, O., \& Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. \textit{{Journal of Multivariate Analysis}}, 88(2), 365--411.

\bibitem{{Deco2013}}
Deco, G., Ponce-Alvarez, A., Mantini, D., Romani, G.~L., Hagmann, P., \& Corbetta, M. (2013). Resting-state functional connectivity emerges from structurally and dynamically shaped slow linear fluctuations. \textit{{Journal of Neuroscience}}, 33(27), 11239--11252.

\bibitem{{Deco2014}}
Deco, G., Ponce-Alvarez, A., Hagmann, P., Romani, G.~L., Mantini, D., \& Corbetta, M. (2014). How local excitation--inhibition ratio impacts the whole brain dynamics. \textit{{Journal of Neuroscience}}, 34(23), 7886--7898.

\bibitem{{SanzLeon2013}}
Sanz Leon, P., Knock, S.~A., Woodman, M.~M., et~al. (2013). The Virtual Brain: a simulator of primate brain network dynamics. \textit{{Frontiers in Neuroinformatics}}, 7, 10.

\bibitem{{Breakspear2017}}
Breakspear, M. (2017). Dynamic models of large-scale brain activity. \textit{{Nature Neuroscience}}, 20(3), 340--352.

\bibitem{{Friston2014}}
Friston, K.~J., Kahan, J., Biswal, B., \& Razi, A. (2014). A DCM for resting state fMRI. \textit{{NeuroImage}}, 94, 396--407.

\bibitem{{Finn2015}}
Finn, E.~S., Shen, X., Scheinost, D., et~al. (2015). Functional connectome fingerprinting: identifying individuals using patterns of brain connectivity. \textit{{Nature Neuroscience}}, 18(11), 1664--1671.

\bibitem{{Frey1997}}
Frey, U., \& Morris, R.~G.~M. (1997). Synaptic tagging and long-term potentiation. \textit{{Nature}}, 385(6616), 533--536.

\bibitem{{Clopath2008}}
Clopath, C., Ziegler, L., Vasilaki, E., B\"using, L., \& Gerstner, W. (2008). Tag-trigger-consolidation: a model of early and late long-term-potentiation and depression. \textit{{PLoS Computational Biology}}, 4(12), e1000248.

\bibitem{{Redondo2011}}
Redondo, R.~L., \& Morris, R.~G.~M. (2011). Making memories last: the synaptic tagging and capture hypothesis. \textit{{Nature Reviews Neuroscience}}, 12(1), 17--30.

\bibitem{{Bienenstock1982}}
Bienenstock, E.~L., Cooper, L.~N., \& Munro, P.~W. (1982). Theory for the development of neuron selectivity: orientation specificity and binocular interaction in visual cortex. \textit{{Journal of Neuroscience}}, 2(1), 32--48.

\bibitem{{Oja1982}}
Oja, E. (1982). Simplified neuron model as a principal component analyzer. \textit{{Journal of Mathematical Biology}}, 15(3), 267--273.

\bibitem{{Zenke2013}}
Zenke, F., Hennequin, G., \& Gerstner, W. (2013). Synaptic plasticity in neural networks needs homeostasis with a fast rate detector. \textit{{PLoS Computational Biology}}, 9(11), e1003330.

\bibitem{{Zenke2017}}
Zenke, F., Gerstner, W., \& Ganguli, S. (2017). The temporal paradox of Hebbian learning and homeostatic plasticity. \textit{{Current Opinion in Neurobiology}}, 43, 166--176.

\bibitem{{Turrigiano2008}}
Turrigiano, G.~G. (2008). The self-tuning neuron: synaptic scaling of excitatory synapses. \textit{{Cell}}, 135(3), 422--435.

\bibitem{{Schaefer2018}}
Schaefer, A., Kong, R., Gordon, E.~M., et~al. (2018). Local-global parcellation of the human cerebral cortex from intrinsic functional connectivity MRI. \textit{{Cerebral Cortex}}, 28(9), 3095--3114.

\bibitem{{Royer2022}}
Royer, J., Rodr\'iguez-Cruces, R., Tavakol, S., et~al. (2022). An open MRI dataset for multiscale neuroscience (MICA-MICs). \textit{{Scientific Data}}, 9, 569.

\bibitem{{Howard2020}}
Howard, J.~D., Reynolds, R., Smith, D.~E., Voss, J.~L., Schoenbaum, G., \& Kahnt, T. (2020). Targeted stimulation of human orbitofrontal networks disrupts outcome-guided behavior. \textit{{Current Biology}}, 30(3), 490--498.e4.

\bibitem{{Areshenkoff2022}}
Areshenkoff, C., Gale, D.~J., Standage, D., Nashed, J.~Y., Flanagan, J.~R., \& Gallivan, J.~P. (2022). Neural excursions from low-dimensional manifold structure explain inter-individual differences in human motor learning. \textit{{Nature Communications}}, 13, 3051.

\bibitem{{GarzaVillarreal2021}}
Garza-Villarreal, E.~A., Alcal\'a-Lozano, R., Fernandez-Lozano, S., et~al. (2021). Clinical and functional connectivity outcomes of 5-Hz repetitive transcranial magnetic stimulation as an add-on treatment in cocaine use disorder: a double-blind randomized controlled trial. \textit{{Biological Psychiatry: Cognitive Neuroscience and Neuroimaging}}, 6(7), 745--757.

\bibitem{{Dobrushina2020}}
Dobrushina, O.~R., Vlasova, R.~M., Rumshiskaya, A.~D., et~al. (2020). Modulation of intrinsic brain connectivity by implicit electroencephalographic neurofeedback. \textit{{Frontiers in Human Neuroscience}}, 14, 192.

\bibitem{{Nilsonne2017}}
Nilsonne, G., Tamm, S., Schwarz, J., et~al. (2017). Intrinsic brain connectivity after partial sleep deprivation in young and older adults: results from the Stockholm Sleepy Brain study. \textit{{Scientific Reports}}, 7, 9422.

\bibitem{{Fox2012}}
Fox, M.~D., Buckner, R.~L., White, M.~P., Greicius, M.~D., \& Pascual-Leone, A. (2012). Efficacy of transcranial magnetic stimulation targets for depression is related to intrinsic functional connectivity with the subgenual cingulate. \textit{{Biological Psychiatry}}, 72(7), 595--603.

\bibitem{{Siddiqi2021}}
Siddiqi, S.~H., Schaper, F.~L.~W.~V.~J., Horn, A., et~al. (2021). Brain stimulation and brain lesions converge on common causal circuits in neuropsychiatric disease. \textit{{Nature Human Behaviour}}, 5(12), 1707--1716.

\bibitem{{Smith1968}}
Smith, R.~A. (1968). Matrix equation $XA + BX = C$. \textit{{SIAM Journal on Applied Mathematics}}, 16(1), 198--201.

\bibitem{{Cox2002}}
Cox, S.~M., \& Matthews, P.~C. (2002). Exponential time differencing for stiff systems. \textit{{Journal of Computational Physics}}, 176(2), 430--455.

\bibitem{{Kevrekidis2003}}
Kevrekidis, I.~G., Gear, C.~W., Hyman, J.~M., Kevrekidis, P.~G., Runborg, O., \& Theodoropoulos, C. (2003). Equation-free, coarse-grained multiscale computation. \textit{{Communications in Mathematical Sciences}}, 1(4), 715--762.

\bibitem{{Chen2008}}
Chen, J., \& Chen, Z. (2008). Extended Bayesian information criteria for model selection with large model spaces. \textit{{Biometrika}}, 95(3), 759--771.

\bibitem{{Self1987}}
Self, S.~G., \& Liang, K.-Y. (1987). Asymptotic properties of maximum likelihood estimators and likelihood ratio tests under nonstandard conditions. \textit{{Journal of the American Statistical Association}}, 82(398), 605--610.

\bibitem{{Davies1987}}
Davies, R.~B. (1987). Hypothesis testing when a nuisance parameter is present only under the alternative. \textit{{Biometrika}}, 74(1), 33--43.

\end{{thebibliography}}

\end{{document}}
"""
    return tex


def compile_monograph(out_pdf: Path | None = None) -> Path:
    out_pdf = out_pdf or (REPO_ROOT / "results/Brain_Rewire_V8_Comprehensive_Technical_Monograph_Rev2.pdf")
    tex_src = _build_latex_source()

    with tempfile.TemporaryDirectory(prefix="brain_rewire_monograph_rev2_") as tmp:
        tdir = Path(tmp)
        tex_file = tdir / "monograph_rev2.tex"
        tex_file.write_text(tex_src, encoding="utf-8")

        cmd = [
            "pdflatex",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "--disable-installer",
            f"-output-directory={tdir}",
            str(tex_file),
        ]
        for run_idx in range(1, 4):
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=45,
            )
            if proc.returncode != 0:
                log_p = tdir / "monograph_rev2.log"
                tail = "\n".join((log_p.read_text(encoding="utf-8", errors="replace") if log_p.exists() else proc.stdout).splitlines()[-60:])
                raise RuntimeError(f"pdflatex pass {run_idx} failed:\n{tail}")

        log_text = (tdir / "monograph_rev2.log").read_text(encoding="utf-8", errors="replace")
        overfull = [ln for ln in log_text.splitlines() if "Overfull \\hbox" in ln]
        undef = [ln for ln in log_text.splitlines() if "undefined" in ln.lower() or "Warning: Reference" in ln or "Warning: Citation" in ln]
        print(f"[Monograph Rev2] Compiled 3 passes cleanly! Overfull hbox count: {len(overfull)} | Undef warnings: {len(undef)}", flush=True)
        for ln in overfull[:20]:
            print(f"  WARN: {ln}", flush=True)
        for ln in undef[:20]:
            print(f"  UNDEF: {ln}", flush=True)

        built_pdf = tdir / "monograph_rev2.pdf"
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built_pdf, out_pdf)
        print(f"[Monograph Rev2] Saved -> {out_pdf} ({out_pdf.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
    return out_pdf


if __name__ == "__main__":
    compile_monograph()
