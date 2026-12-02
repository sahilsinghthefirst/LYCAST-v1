# Version 8 Final Scientific Report: Two-Stage STC + Pulsed Closed-Loop Plasticity & Untouched External Triad

- **Pre-Registration Lock (`FREEZE_LOG_V8.md`):** Sealed UTC `2026-11-30T04:07:43.425935+00:00` strictly after Stages `V8-E0`, `V8-E0.5`, `V8-E1`, and `V8-E2` passed ALL hard Gate A checks and BEFORE opening any post-intervention scan of `ds003037`, `ds001408`, or `ds004021`.
- **Canonical Cellular Timescales (Selected in Gate A `V8-E0.5`):** `tau_z = 1.0 h`, `tau_c = 7.0 d`, `tau_g = 3.0 h`, `tau_theta = 56.0 d`.
- **Baseline MOU Atlas:** `25 / 25` pre-intervention baseline MOU adapters (`20` V4–V7 reused read-only + `5` new V8-E2 external arms) with **`0.0000` PSD clipping**.
- **Immutability & Invariants:** Patches 1–3 and V4 Invariant 2 (`average` excluded) 100% preserved.

## 1. Stage V8-E3: Joint-7 & Joint-11 Nested STC Hierarchy (`M0`..`M5`)

### A. Primary Joint-7 (`LinResp`, `v_proj = 360.1346`, BIC winner = **`M3_STC_Core`**, EBIC winner = **`M3_STC_Core`**)

| Model | $k$ | $\hat{\eta}$ | $\hat{\alpha}$ | $\hat{\beta}$ | $\hat{\gamma}$ | $\hat{\rho}$ | $\Delta\chi^2$ | $\Delta\text{BIC}$ | $\Delta\text{EBIC}$ | $r^2_{\text{proj}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0_Null` | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | +0.000 | +0.000 | +0.000 | 0.0000 |
| `M1_Gain_Only` | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | +0.000 | -6.000 | -7.609 | 0.0000 |
| `M2_Fast_Tag` | 2 | 1.910 | 0.000 | 0.000 | 2.554 | 0.500 | +30.828 | +18.828 | +15.609 | 0.5983 |
| `M3_STC_Core` | 3 | 1.622 | 3.502 | 0.000 | 2.091 | 0.500 | +47.104 | +29.104 | +24.275 | 0.8267 |
| `M4_Unified_Sym_STC` | 4 | 1.622 | 3.502 | 0.000 | 2.091 | 0.500 | +47.104 | +23.104 | +16.666 | 0.8267 |
| `M5_Unified_Directed_STC` | 5 | 1.622 | 3.502 | 0.000 | 2.091 | 0.500 | +47.104 | +17.104 | +9.057 | 0.8267 |

### B. Primary Joint-11 (`LinResp`, `30 min -> 26 w`, `v_proj = 370.7378`, BIC winner = **`M3_STC_Core`**, EBIC winner = **`M3_STC_Core`**)

| Model | $k$ | $\hat{\eta}$ | $\hat{\alpha}$ | $\hat{\beta}$ | $\hat{\gamma}$ | $\hat{\rho}$ | $\Delta\chi^2$ | $\Delta\text{BIC}$ | $\Delta\text{EBIC}$ | $r^2_{\text{proj}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0_Null` | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | +0.000 | +0.000 | +0.000 | 0.0000 |
| `M1_Gain_Only` | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | +0.000 | -6.000 | -7.609 | 0.0000 |
| `M2_Fast_Tag` | 2 | 1.626 | 0.000 | 0.000 | 2.257 | 0.500 | +22.084 | +10.084 | +6.865 | 0.5738 |
| `M3_STC_Core` | 3 | 1.485 | 3.687 | 0.000 | 1.978 | 0.500 | +38.258 | +20.258 | +15.430 | 0.8363 |
| `M4_Unified_Sym_STC` | 4 | 1.485 | 3.687 | 0.000 | 1.978 | 0.500 | +38.258 | +14.258 | +7.820 | 0.8363 |
| `M5_Unified_Directed_STC` | 5 | 1.485 | 3.687 | 0.000 | 1.978 | 0.500 | +38.258 | +8.258 | +0.211 | 0.8363 |

- **Joint-7 Nested Wilks LRTs:** `M5 vs M0`: $\Delta\chi^2=47.1037$ ($p=5.411e-09$); `M5 vs M4`: $\Delta\chi^2=0.0$ ($p=1.000e+00$).
- **Joint-11 Nested Wilks LRTs:** `M5 vs M0`: $\Delta\chi^2=38.2578$ ($p=3.349e-07$); `M5 vs M4`: $\Delta\chi^2=0.0$ ($p=1.000e+00$).
- **Pre-Registered Uniform Diagnostic #1 (Direct Scalar Drive):** Joint-7 Direct winner BIC/EBIC = `M3_STC_Core` / `M3_STC_Core` (`M5 dChi2 = +43.425`, `v_proj = 358.2964`); Joint-11 Direct winner BIC/EBIC = `M3_STC_Core` / `M3_STC_Core` (`M5 dChi2 = +42.983`, `v_proj = 364.8317`).
- **`ds002766` Post-Cast Rebound Summary:** `{"mean_overshoot_M3_STC_Core_J7": 0.1185, "mean_overshoot_M5_Directed_J7": 0.1185, "mean_overshoot_M5_Directed_J11": 0.1155, "mean_mae_M3_STC_Core_J7": 0.2051, "mean_mae_M5_Directed_J7": 0.2051, "mean_mae_M5_Directed_J11": 0.2055}`

## 2. Stage V8-E4: 7-Fold & 11-Fold LOIO Transfer, 6 Real Controls & Sleep Boundary

- **7-Fold LOIO (`Joint-7`):** EBIC-winner `{'wb_beats': '5/7', 'tgt_beats': '6/7', 'redistr_beats': '6/7', 'alff_beats': '4/7', 'either_tgt_or_wb_or_red': '6/7'}` | M5 Directed `{'wb_beats': '5/7', 'tgt_beats': '6/7', 'redistr_beats': '6/7', 'alff_beats': '4/7', 'either_tgt_or_wb_or_red': '6/7'}`.
- **11-Fold LOIO (`Joint-11`):** EBIC-winner `{'wb_beats': '6/11', 'tgt_beats': '8/11', 'redistr_beats': '7/11', 'alff_beats': '6/11', 'either_tgt_or_wb_or_red': '9/11'}` | M5 Directed `{'wb_beats': '7/11', 'tgt_beats': '7/11', 'redistr_beats': '8/11', 'alff_beats': '6/11', 'either_tgt_or_wb_or_red': '10/11'}`.
- **All 6 Independent Human Controls (`n = 122`):** Synaptic false alarms = **`0/6`**, Total false alarms (incl. `M1_Gain_Only`) = **`0/6`**.

| Held-Out Cohort (11-Fold LOIO) | Fold EBIC Winner | M5 WB MSE Gain | M5 Tgt MSE Gain | M5 Redistr | M5 Cos Sim |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `ds002766_cast` | `M2_Fast_Tag` | +2.98% (PASS) | -7.54% (MISS) | PASS | +0.1780 |
| `ds007022_training` | `M3_STC_Core` | -2692.19% (MISS) | -3509.84% (MISS) | MISS | +0.2757 |
| `scidata2025_rtms` | `M3_STC_Core` | +0.13% (PASS) | +0.31% (PASS) | PASS | +0.0496 |
| `ds006693_aOFC_cTBS` | `M3_STC_Core` | -0.55% (MISS) | +3.18% (PASS) | PASS | -0.1954 |
| `ds006693_pOFC_cTBS` | `M3_STC_Core` | +2.86% (PASS) | +3.15% (PASS) | PASS | +0.5425 |
| `ds005598_reward_motor` | `M3_STC_Core` | +4.94% (PASS) | +13.31% (PASS) | PASS | +0.2392 |
| `ds005598_visuomotor_rot` | `M0_Null` | +5.10% (PASS) | +7.12% (PASS) | PASS | +0.2441 |
| `ds008064_trd_rtms` | `M3_STC_Core` | -0.48% (MISS) | -0.15% (MISS) | PASS | -0.0824 |
| `ds001927_fro_1Hz_rTMS` | `M3_STC_Core` | +1.00% (PASS) | +0.82% (PASS) | MISS | +0.1148 |
| `ds001927_occ_1Hz_rTMS` | `M3_STC_Core` | -6.09% (MISS) | -6.22% (MISS) | PASS | -0.4851 |
| `ds001927_ctr_1Hz_rTMS` | `M3_STC_Core` | +0.66% (PASS) | +0.24% (PASS) | MISS | +0.1054 |

### Six Independent Human Sanity & Double-Blind Sham Controls

| Control Cohort | $n$ | Winner EBIC | Winner BIC | M1 $\Delta\chi^2$ | M5 $\Delta\chi^2$ | Synaptic FA |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| `control1_ds007022_control_arm` | 10 | `M0_Null` | `M0_Null` | +0.05 | +6.11 | **NO** |
| `control2_scidata2025_motor_control` | 15 | `M0_Null` | `M0_Null` | +0.00 | +2.78 | **NO** |
| `control3_ds006693_double_blind_sham_ctbs` | 44 | `M0_Null` | `M0_Null` | +0.42 | +0.42 | **NO** |
| `control4_msc_patch3_stationary` | 8 | `8/8 clean` | — | — | — | **NO** |
| `control5_ds003037_double_blind_sham_rtms` | 19 | `M0_Null` | `M0_Null` | +0.00 | +8.78 | **NO** |
| `control6_ds001408_double_blind_sham_nf` | 26 | `M0_Null` | `M0_Null` | +0.00 | +1.96 | **NO** |

## 3. Stage V8-E5: Strictly Zero-Shot Untouched External Validation Triad & Clinical/Behavioral Linkage

| Untouched External Arm | $n$ | V8 J11-M5 WB | V8 J11-M5 Tgt | V8 J11-M5 Red | V8 J11-M5 ALFF | V8 Cos | V7 M4 Tgt | V6 Open-Loop Tgt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ds003037_active_rtms` | 22 | +0.10% | -1.19% (MISS) | PASS | PASS | +0.0394 | -12.80% | +5.23% |
| `ds003037_sham_to_active_crossover` | 13 | -0.41% | -1.17% (MISS) | MISS | PASS | -0.2275 | -7.14% | +2.00% |
| `ds003037_sham_rtms_specificity` | 19 | +0.30% | +1.15% (PASS) | MISS | PASS | +0.1082 | +7.06% | -3.95% |
| `ds001408_active_nf` | 26 | +0.49% | -3.81% (MISS) | MISS | MISS | +0.0723 | +0.10% | +0.05% |
| `ds001408_sham_nf_specificity` | 26 | +1.11% | -11.13% (MISS) | PASS | MISS | +0.1092 | -0.20% | -0.01% |
| `ds004021_visuomotor_adapt_primary` | 32 | -22.71% | -72.44% (MISS) | MISS | PASS | -0.2631 | -1.06% | -0.23% |
| `ds004021_visuomotor_washout_overnight` | 32 | -9.39% | -31.11% (MISS) | PASS | MISS | -0.3569 | -1.72% | -0.34% |

- **Triad Summary (`V8 J11-M5`):** `{"wb_beats": "2/3", "tgt_beats": "0/3", "redistr_beats": "1/3", "alff_beats": "2/3", "tgt_or_red_beats": "1/3", "pos_cos_wb": "2/3"}`
- **Triad Summary (`V8 J7-M5`):** `{"wb_beats": "2/3", "tgt_beats": "0/3", "redistr_beats": "1/3", "alff_beats": "2/3", "tgt_or_red_beats": "1/3", "pos_cos_wb": "2/3"}`
- **Out-of-Sample Behavioral / Clinical Linkage:** `{
  "ds008064_madrs_clinical_zeroshot": {
    "available": true,
    "out_of_sample_source": "frozen_Joint7_M5_zero_shot",
    "n_patients": 15,
    "pearson_r_vs_madrs_drop": -0.3672,
    "pearson_p_value": 0.1781,
    "spearman_rho_vs_madrs_drop": -0.3253,
    "spearman_p_value": 0.2368,
    "pearson_r_vs_madrs_pct": -0.3411,
    "pearson_pct_p_value": 0.2134
  },
  "ds005598_motor_learning_oos": {
    "available": true,
    "csv_path": "data\\v8_parcellated\\ds005598_behavioral\\day1day2_behavioral_data.csv",
    "paradigms": {
      "ds005598_reward_motor": {
        "n_subjects": 26,
        "out_of_sample_source": "loio_joint11_heldout_ds005598_reward_motor",
        "pearson_r_pred_rewiring_vs_error_drop": -0.3536,
        "pearson_p_value": 0.0764,
        "spearman_rho_pred_rewiring_vs_error_drop": -0.306,
        "spearman_p_value": 0.1285
      },
      "ds005598_visuomotor_rot": {
        "n_subjects": 26,
        "out_of_sample_source": "loio_joint11_heldout_ds005598_visuomotor_rot",
        "pearson_r_pred_rewiring_vs_error_drop": -0.0478,
        "pearson_p_value": 0.8168,
        "spearman_rho_pred_rewiring_vs_error_drop": -0.1747,
        "spearman_p_value": 0.3933
      }
    }
  },
  "bids_metadata_audit_untouched_triad": {
    "ds003037": "participants.tsv contains demographics/arm labels only (age, sex, group, educ, exclusion); no public clinical outcome scores in OpenNeuro BIDS.",
    "ds001408": "participants.tsv contains demographics/arm labels only (age, sex, group); no public behavioral/clinical scores in OpenNeuro BIDS.",
    "ds004021": "participants.tsv contains participant_id only; no public behavioral scores in OpenNeuro BIDS."
  }
}`

## 4. Generated 300-DPI Publication Figures (`results/v8/report_figures/`)

1. `results/v8/report_figures/fig1_v8_gate_a_and_multiscale.png`
2. `results/v8/report_figures/fig2_v8_25arm_atlas_baselines.png`
3. `results/v8/report_figures/fig3_v8_e3_nested_hierarchy.png`
4. `results/v8/report_figures/fig4_v8_e4_loio_transfer.png`
5. `results/v8/report_figures/fig5_v8_e4_six_controls_and_sleep.png`
6. `results/v8/report_figures/fig6_v8_e5_untouched_external_and_washout.png`
