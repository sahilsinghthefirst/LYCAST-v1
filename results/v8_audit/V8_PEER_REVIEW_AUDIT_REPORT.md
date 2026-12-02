# Brain Rewire (Version 8) — Read-Only Peer-Review Audit & Errata Report

> **Integrity Charter Verified:** Zero SHA-256 locked source files listed in `FREEZE_LOG_V8_CLEAN.md` were modified, zero locked `results/v8/` JSONs were overwritten, and every null, negative, or inconvenient finding is reported verbatim below.

## Executive Summary of Five Peer-Review Audits

1. **Audit 1 (Provenance, Drive Heterogeneity, Protocol Errata & Table 10 Reconciliation):**
   - Documented exact source space, registration, filtering, confound regression, motion QC, and OpenNeuro/SciDB DOIs across all 12 cohorts (including `10.18112/openneuro.ds007022.v1.1.0` and `10.18112/openneuro.ds008064.v1.0.0`).
   - **Errata Caught & Corrected:**
     - `ds008064`: enrolled/processed `n=23`, **QC-passed & analyzed `n=15`** (all 15 with MADRS; prior Table 3 listed 23).
     - `ds007022`: deterministic pre-registered cap `max_per_arm=10` (`Braille=10, Music=10, Control=10` = 30 total) from the larger OpenNeuro v1.1.0 snapshot.
     - Drive amplitudes are **not** a single constant across cohorts (`|amp| in {0.25, 0.40, 0.42, 0.45, 0.50, 0.55, 0.65}`); `ds007022` coded `+0.42` vs. `+0.30` in `PREREG_DRIVES`, and `scidata2025` used `kappa_stim=0.55`.
     - `ds001927` was coded at `30 min` vs. published `20 min` 1 Hz rTMS, and `ds000201` was coded at `24 h` vs. published `3 h` partial sleep restriction. Read-only sensitivity rollouts under frozen `J11 M3_STC_Core` confirm **all qualitative conclusions are unchanged** (`ds001927` targeted MSE actually improves slightly on all 3 sites at 20 min; `ds000201` preserves `+55.92%` ALFF vs. `-164.50%` WB FC0 dissociation at 3 h).
     - **Table 10 Reconciliation:** In 11-fold LOIO, `M4` achieves `7/11` WB MSE (median `+0.66%`), `9/11` Tgt MSE (median `+0.82%`), `8/11` Redistr., `8/11` positive WB cosines (median `+0.1148`), and `10/11` on the composite union `(WB | Tgt | Redistr)` — replacing the prior ambiguous `'10/11 spatial wins'` phrasing.
2. **Audit 2 (Stronger Suite A Baseline Opponents — 7 Models x 25 Arms + n=76 Fingerprinting):**
   - Static empirical covariance (`FC0 r=0.9540`, `Homo MAE=0.0416`), Ledoit–Wolf (`0.9540` / `0.0420`), and discrete full-noise VAR(1) (`0.9539` / `0.0452`) **match** Two-Timescale MOU's static `FC0` & homotopic MAE (`0.9539` / `0.0453`), proving that static covariance fidelity is largely inherited from exact inverse-Lyapunov matching.
   - The genuine non-trivial advantages of Two-Timescale Cayley–Smith MOU are: (a) **continuous-time dynamics across heterogeneous TRs** with high lag-TR (`0.9423`) and directed lag-1 asymmetry (`0.7612` vs. `0.4938-0.6175` for diagonal-noise twins and `N/A` for static covariance), and (b) **superior latent fingerprinting** (`94.2%` single-matrix $J_0$, `98.6%` joint vs. `89.0%` static carry-forward and `91.4%`/`97.2%` full-noise discrete VAR(1)).
3. **Audit 3 (Single-Arm Power Check & Active-Minus-Sham DiD):**
   - **Single-Arm Power:** Evaluated individually under the exact same `M0..M5` gate used for the 6 control arms, **1/11** active arms clear the coded EBIC synaptic gate (**2/11** under Chen & Chen 2008 EBIC; **1/11** including `M1`), demonstrating honestly that statistical power comes predominantly from multi-cohort pooling (`Joint-7`/`Joint-11`), not single-arm dominance, and placing `0/6` control false alarms in proper power context.
   - **Active-Minus-Sham DiD & Sham MSE Paradox:** Full diagnostic table below separates specific circuit shifts from baseline-to-follow-up regression-to-the-mean (RTM) and variance scaling.
4. **Audit 4 (Subject-Cluster Pre/Post Permutation Null N=250 & Exact EBIC):**
   - **Exact EBIC Formula Clarification:** `inversion.py` coded linear per-parameter EBIC penalty $k(\max(\ln n_\text{eff}, 6) + \ln 5)$, which is **strictly stricter** than Chen & Chen (2008)'s $k\max(\ln n_\text{eff}, 6) + \ln\binom{5}{k}$ (`18.09 + 4.83 = 22.92` vs. `18.09 + 2.30 = 20.39` at $k=3$). Under **both** formulas, `M3_STC_Core` wins unanimously across all 4 inversions.
   - **Empirical Permutation Null (`N_perm = 250`):** Joint subject-cluster sign-flips (preserving repeated-measures in `ds005598` & `ds001927`) yield Joint-7 null `M3` $\Delta\chi^2$ mean `2.70`, 95th `11.89`, 99th `17.46`, max `41.42` (exact-ODE certified max `16.18`) vs. locked observed `47.10` (**empirical $p = 0.00398$**); Joint-11 null mean `2.95`, 95th `10.94`, 99th `20.76`, max `32.40` (exact-ODE max `26.91`) vs. locked observed `38.26` (**empirical $p = 0.00398$**).
5. **Audit 5 (Participant Baseline-Swap Personalization Test, n=211 across 8 Active Arms):**
   - **Inconvenient / Null Pooled Result Reported Transparently:** Pooled across all `n=211` subject-arm observations, single-scan **Own Baseline Twins underperform both Swapped Twins and Group-Average Twins** (`WB MSE` diff `+0.000580`, own better only `23.2%`; `Cos WB` own `-0.0960` vs. swapped `+0.0147`).
   - Positive personalization appears only on 2/8 focal neuromodulation arms (`ds008064` TRD rTMS: WB $p=0.024$, Tgt $p=0.008$, Cos $+0.0933, p=0.001$; `ds006693_aOFC` cTBS: Tgt $p=0.0001$), whereas all 6 positive-potentiation/noisy single-scan arms show strongly negative own-twin cosine (`-0.05` to `-0.22`) because multiplicative potentiation ($R_t > 1$) amplifies single-scan baseline sampling noise ($+\epsilon_s$), directly anti-correlating with empirical post-minus-pre regression to the mean ($-\epsilon_s$).

---

## Audit 1 — Preprocessing Provenance, Drive Table & Protocol Sensitivity

| Cohort | DOI | TR (s) | Proc | QC $n$ | Scans | Registration / Source Space | Filtering & Confounds | Motion / QC |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| `ds002766` | `10.18112/openneuro.ds002766.v3.0.2` | 2.2 / 1.1 | 3 | 3 | 152 | Upstream CIFTI-2 fs_LR32k derivatives (.dtseries.nii) mapped via Schaefer-200 .dlabel.nii | Upstream precision-fMRI denoised CIFTI; parcel mean extraction | Upstream binary frame tmask (FD <= 0.2 mm in Newbold 2020) |
| `ds007022` | `10.18112/openneuro.ds007022.v1.1.0` | 1.41 | 30 | 30 | 190 | fMRIPrep derivative space-MNI152NLin2009cAsym_desc-preproc_bold (direct affine lookup) | 6 motion + WM + CSF + fMRIPrep DCT cosine high-pass (0.008 Hz); no extra low-pass | Framewise FD <= 0.50 mm (drop initial 4 frames; fallback if <35% kept); raw file >= 100 MB |
| `scidata2025_rtms` | `10.57760/sciencedb.27771` | 2.0 | 46 | 46 | 92 | Native EPI -> MNI152 EPI template (12-DOF affine on baseline; 6-DOF rigid post->baseline); mean NCC=0.8725 | Top-5 interior WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz 4th-order zero-phase Butterworth | DVARS MAD z > 3.5 spike scrubbing (drop initial frames); min MNI NCC=0.8366 |
| `ds006693` | `10.18112/openneuro.ds006693.v1.0.0` | 1.5 | 46 | 44 | 275 | Native 2-echo EPI (TE=14.6, 39.04 ms) T2*-optimal combination; 12-DOF baseline->MNI (echo-2) + 6-DOF rigid within-subject; mean NCC=0.8362 | Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth | DVARS MAD z > 3.5 spike scrub (drop 5 initial); MNI NCC >= 0.72, empty parcels <= 5 |
| `ds005598` | `10.18112/openneuro.ds005598.v1.0.0` | 2.0 | 37 | 36 | 258 | Native EPI N4-lite bias-flattened 12-DOF affine baseline->MNI + 6-DOF rigid within-subject; mean NCC=0.8422 | Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth | DVARS MAD z > 3.5 spike scrub (drop 5 initial); MNI NCC >= 0.72, empty parcels <= 5 |
| `ds008064` | `10.18112/openneuro.ds008064.v1.0.0` | 3.0 | 23 | 15 | 46 | Native EPI N4-lite 12-DOF affine baseline->MNI + 6-DOF rigid post->baseline; mean NCC=0.8261 | Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth | 6-DOF mean FD <= 0.50 mm + DVARS MAD z > 3.5 scrub + MNI NCC >= 0.78 + empty <= 5 + kept >= 60 |
| `ds001927` | `10.18112/openneuro.ds001927.v1.0.0` | 1.25 | 23 | 23 | 138 | Native EPI N4-lite 12-DOF affine baseline->MNI + 6-DOF rigid within-subject; mean NCC=0.8948 | Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth | 6-DOF mean FD <= 0.50 mm + DVARS MAD z > 3.5 scrub + MNI NCC >= 0.78 + empty <= 5 + kept >= 60 |
| `ds003037` | `10.18112/openneuro.ds003037.v1.0.0` | 2.0 | 44 | 41 | 102 | Native EPI N4-lite 12-DOF affine baseline->MNI + 6-DOF rigid within-subject; mean NCC=0.8451 | Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth | 6-DOF mean FD <= 0.50 mm + DVARS MAD z > 3.5 scrub + MNI NCC >= 0.78 + empty <= 5 + kept >= 60 |
| `ds001408` | `10.18112/openneuro.ds001408.v1.0.2` | 2.0 | 52 | 52 | 104 | Native EPI N4-lite 12-DOF affine baseline->MNI + 6-DOF rigid within-subject; mean NCC=0.8757 | Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth | 6-DOF mean FD <= 0.50 mm + DVARS MAD z > 3.5 scrub + MNI NCC >= 0.78 + empty <= 5 + kept >= 60 |
| `ds004021` | `10.18112/openneuro.ds004021.v1.0.1` | 2.0 | 32 | 32 | 192 | Native EPI N4-lite 12-DOF affine baseline->MNI + 6-DOF rigid within-subject; mean NCC=0.8453 | Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth | 6-DOF mean FD <= 0.50 mm + DVARS MAD z > 3.5 scrub + MNI NCC >= 0.78 + empty <= 5 + kept >= 60 |
| `ds000201` | `10.18112/openneuro.ds000201.v1.0.3` | 2.5 | 80 | 78 | 160 | Native EPI N4-lite 12-DOF affine baseline->MNI + 6-DOF rigid within-subject; mean NCC=0.8831 | Top-5 WM/CSF aCompCor + linear/quad detrend + 0.01-0.10 Hz zero-phase Butterworth | 6-DOF mean FD <= 0.50 mm + DVARS MAD z > 3.5 scrub + MNI NCC >= 0.78 + empty <= 5 + kept >= 60 |
| `ds000224` | `10.18112/openneuro.ds000224.v1.0.3` | 2.2 | 10 | 8 | 48 | Upstream CIFTI-2 fs_LR32k derivatives mapped via Schaefer-200 .dlabel.nii | Upstream precision-fMRI denoised CIFTI; parcel mean extraction | Upstream binary frame tmask (FD <= 0.2 mm); Patch-3 excludes sub-MSC02 & sub-MSC06 |

### Per-Cohort Coded Drive Parameters (`constants_vary_across_cohorts = True`)

| Cohort | Physics | Sign | Amp | Duration / Duty | #Stim / #Circuit | Note / Discrepancy |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| `ds002766_cast` | direct (behavioral disuse) | -1 | -0.65 | 13 d cast (of 14 d) + 10 d post-cast recovery (1.000 (24/7 continuous)) | 2 / 2 | Matches PREREG_DRIVES (-0.65); active drive during cast scans (has_active_obs_drive=True) |
| `ds007022_training` | direct (behavioral skill) | +1 | +0.42 | 182 d pulsed (ses-0..ses-4; eval ses-2,3,4 = 42,91,182 d) + 75 d follow-up (1.0 h / 24.0 h (0.0417)) | 9 / 35 | DISCREPANCY FLAGGED: PREREG_DRIVES dict lists +0.30, but build_v8_ds007022_cohort() line 306 sets drv[hand_sommot]=+0.42 |
| `scidata2025_rtms` | linresp (focal rTMS); direct on Control 2 | +1 | +0.55 | 7 d daily pulsed (0.75 h (45 min) / 24.0 h (0.03125)) | 24 / 24 | kappa_stim=0.55 in build_v8_scidata2025_cohort() line 395 (drive_profile normalized by max; PREREG_DRIVES=+0.45 only scales relative weights) |
| `ds006693_aOFC_cTBS` | linresp (focal cTBS) | -1 | -0.55 | 20 min active + 15 min post-rest (Acute single session (20m on / 15m rest)) | 2 / 4 | kappa_stim=0.55, b_stim[tms_nodes]=-1.0 (matches PREREG_DRIVES=-0.55) |
| `ds006693_pOFC_cTBS` | linresp (focal cTBS) | -1 | -0.55 | 20 min active + 15 min post-rest (Acute single session (20m on / 15m rest)) | 1 / 5 | kappa_stim=0.55, b_stim[tms_nodes]=-1.0 (matches PREREG_DRIVES=-0.55) |
| `ds005598_reward_motor` | direct (behavioral motor) | +1 | +0.40 | 60 min active + 10 min post-rest (Acute single session (60m on / 10m rest)) | 35 / 35 | Primary LH_SomMot=+0.40, secondary LH_DorsAttn+Limbic_OFC=+0.20 (0.5x) |
| `ds005598_visuomotor_rot` | direct (behavioral motor) | +1 | +0.40 | 60 min active + 10 min post-rest (Acute single session (60m on / 10m rest)) | 71 / 71 | Primary LH_SomMot=+0.40, secondary bilateral DorsAttn+Vis=+0.20 (0.5x) |
| `ds008064_trd_rtms` | linresp (focal rTMS) | +1 | +0.50 | 42 d (6 weeks) daily pulsed (0.50 h (30 min) / 24.0 h (0.0208)) | 3 / 12 | kappa_stim=0.50 (lower than 0.55 used in scidata2025/ds006693/ds001927) |
| `ds001927_fro_1Hz_rTMS` | linresp (focal 1 Hz rTMS) | -1 | -0.55 | Coded: 30 min active + 10 min post-rest (Published protocol: 20 min) (Acute single session (30m coded vs 20m published)) | 1 / 12 | kappa_stim=0.55, polarity=-1.0; readout expanded to >=12 nodes via frozen J0 if <4 spread parcels |
| `ds001927_occ_1Hz_rTMS` | linresp (focal 1 Hz rTMS) | -1 | -0.55 | Coded: 30 min active + 10 min post-rest (Published protocol: 20 min) (Acute single session (30m coded vs 20m published)) | 3 / 12 | kappa_stim=0.55, polarity=-1.0; readout expanded to >=12 nodes via frozen J0 if <4 spread parcels |
| `ds001927_ctr_1Hz_rTMS` | linresp (focal 1 Hz rTMS) | -1 | -0.55 | Coded: 30 min active + 10 min post-rest (Published protocol: 20 min) (Acute single session (30m coded vs 20m published)) | 5 / 5 | kappa_stim=0.55, polarity=-1.0; readout expanded to >=12 nodes via frozen J0 if <4 spread parcels |
| `ds003037_active_rtms (+sham/xov)` | linresp (focal 5 Hz rTMS) | +1 | +0.50 | 14 d (2 weeks) daily pulsed (0.50 h (30 min) / 24.0 h (0.0208)) | 2 / 12 | kappa_stim=0.50, polarity=+1.0 |
| `ds001408_active_nf (+sham)` | linresp (focal ILF EEG NF) | +1 | +0.40 | 30 min active + 10 min post-rest (Acute single session (30m on / 10m rest)) | 7 / 7 | kappa_stim=0.40 (lowest focal neuromod amplitude), polarity=+1.0 |
| `ds004021_visuomotor_adapt` | direct (behavioral motor) | +1 | +0.45 | 2-day 6-run: 45m adapt + 30m wash + 22.5h overnight + 45m adapt + 30m wash (Two 45 min active blocks across 24 h) | 14 / 14 | Direct drv[nodes]=+0.45 (higher than ds005598 +0.40) |
| `ds000201_sleep_deprivation` | direct (continuous global) | -1 | -0.25 | Coded: 24 h (1.0 d) continuous (Published protocol: 3 h partial sleep restriction) (1.000 continuous) | 200 / 200 | Uniform global drive=-0.25 across all 200 parcels; has_active_obs_drive=True |

### Protocol Discrepancy Sensitivity (Frozen `J11 M3_STC_Core`, Read-Only)

| Cohort | Change | WB MSE Gain (Coded -> Corr) | Tgt MSE Gain (Coded -> Corr) | WB Cos (Coded -> Corr) | ALFF Gain (Coded -> Corr) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ds001927_fro_1Hz_rTMS` | 30m -> 20m | +0.991% -> +0.816% (-0.175%) | +0.822% -> +0.870% (+0.048%) | +0.1150 -> +0.1168 | +0.81% -> +1.01% |
| `ds001927_occ_1Hz_rTMS` | 30m -> 20m | -5.593% -> -4.028% (+1.565%) | -5.664% -> -4.075% (+1.589%) | -0.4868 -> -0.4836 | -2.16% -> -1.05% |
| `ds001927_ctr_1Hz_rTMS` | 30m -> 20m | +0.663% -> +0.539% (-0.124%) | +0.233% -> +0.526% (+0.293%) | +0.1057 -> +0.1090 | +0.06% -> +0.75% |
| `ds000201_sleep_deprivation` | 24h -> 3h | -235.32% -> -164.50% (+70.83%) | -235.32% -> -164.50% | -0.3309 -> -0.3444 | +59.24% -> +55.92% (-3.32%) |

---

## Audit 2 — Stronger Suite A Baseline Opponents (7 Models x 25 Arms + n=76 Fingerprinting)

| Model | Dyn / Cont | Mean FC0 $r$ | Homo. MAE | Lag-TR $r$ | Lag-1 Asym $r$ | PSD Clip | Static Gate | Top-1 ID (FC0 / Param / Joint) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `empirical_cov_carryforward` | No / No | 0.9540 | 0.0416 | N/A | N/A | 0.0000 | 25/25 | 89.0% / 89.0% / — |
| `ledoit_wolf_cov_carryforward` | No / No | 0.9540 | 0.0420 | N/A | N/A | 0.0000 | 25/25 | 89.0% / 89.0% / — |
| `var1_diag_q` | Yes / No | 0.8597 | 0.2592 | 0.8397 | 0.6022 | 0.0000 | 0/25 | 87.6% / 91.4% / — |
| `var1_full_noise_q` | Yes / No | 0.9539 | 0.0452 | 0.9423 | 0.7610 | 0.0000 | 25/25 | 89.0% / 91.4% / **97.2%** |
| `mou_ec_diag_q` | Yes / Yes | 0.8551 | 0.2516 | 0.8499 | 0.6175 | 0.0000 | 0/25 | 88.1% / 94.2% / — |
| `mindy` | Yes / Yes | 0.8033 | 0.1993 | 0.7863 | 0.4938 | 0.0000 | 0/25 | 83.1% / 81.2% / — |
| `two_timescale_cayley_smith_mou` | Yes / Yes | 0.9539 | 0.0453 | 0.9423 | 0.7612 | 0.0000 | 25/25 | 89.0% / 94.2% / **98.6%** |

---

## Audit 3 — Single-Arm Power Check (11 Active Arms) & Active-Minus-Sham DiD

Single-arm gate pass rates: **1/11** coded EBIC synaptic, **2/11** Chen–Chen (2008) EBIC synaptic, **1/11** any non-null (incl. M1).

| Active Arm | $n$ | $n_{\text{eff}}$ | $v_{\text{proj}}$ | $M_1 \Delta\chi^2$ | $M_3 \Delta\chi^2$ | $M_5 \Delta\chi^2$ | $M_3 \Delta\text{BIC}$ | $M_3 \Delta\text{EBIC}$ (Coded / CC) | Winner (Coded / CC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ds002766_cast` | 3 | 21 | 99.6 | +2.46 | +81.18 | +81.42 | +63.18 | +58.35 / +60.87 | `M3_STC_Core` / `M3_STC_Core` |
| `ds007022_training` | 20 | 60 | 393.0 | +0.00 | +4.65 | +6.48 | -13.35 | -18.18 / -15.66 | `M0_Null` / `M0_Null` |
| `scidata2025_rtms` | 31 | 31 | 180.6 | +0.12 | +0.12 | +0.75 | -17.88 | -22.71 / -20.18 | `M0_Null` / `M0_Null` |
| `ds006693_aOFC_cTBS` | 21 | 42 | 282.0 | +0.58 | +0.58 | +0.58 | -17.42 | -22.25 / -19.72 | `M0_Null` / `M0_Null` |
| `ds006693_pOFC_cTBS` | 23 | 46 | 713.1 | +0.00 | +8.54 | +8.58 | -9.46 | -14.29 / -11.76 | `M0_Null` / `M0_Null` |
| `ds005598_reward_motor` | 36 | 36 | 496.7 | +0.00 | +9.43 | +13.11 | -8.57 | -13.40 / -10.88 | `M0_Null` / `M0_Null` |
| `ds005598_visuomotor_rot` | 36 | 36 | 316.2 | +0.00 | +15.17 | +15.17 | -2.83 | -7.66 / -5.14 | `M0_Null` / `M2_Fast_Tag` |
| `ds008064_trd_rtms` | 15 | 15 | 316.9 | +6.68 | +9.09 | +10.75 | -8.91 | -13.74 / -11.22 | `M0_Null` / `M0_Null` |
| `ds001927_fro_1Hz_rTMS` | 23 | 23 | 760.0 | +0.02 | +0.08 | +0.12 | -17.92 | -22.75 / -20.22 | `M0_Null` / `M0_Null` |
| `ds001927_occ_1Hz_rTMS` | 23 | 23 | 941.6 | +0.75 | +0.75 | +0.75 | -17.25 | -22.07 / -19.55 | `M0_Null` / `M0_Null` |
| `ds001927_ctr_1Hz_rTMS` | 23 | 23 | 421.7 | +0.00 | +0.78 | +0.94 | -17.22 | -22.05 / -19.52 | `M0_Null` / `M0_Null` |

### Active-Minus-Sham Difference-in-Differences (DiD) & Sham WB-MSE Paradox Diagnosis

| RCT Pair | $n_{\text{act}}/n_{\text{shm}}$ | DiD WB Gain | DiD Tgt Gain | DiD WB Cos | DiD ALFF Gain | Corr(obs, preFC) Act / Shm | RTM Share of $\langle y, \hat{y}\rangle$ Act / Shm | Resid. Specific Cos Act / Shm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ds006693_aOFC_vs_arm_sham` | 21/21 | -0.18% | +5.59% | -0.0363 | +0.16% | -0.323 / -0.280 | 39.3% / 15.0% | -0.1347 / -0.1759 |
| `ds006693_pOFC_vs_arm_sham` | 23/23 | +4.14% | +5.24% | +0.5869 | +0.45% | -0.347 / -0.255 | 93.9% / 59.3% | +0.0877 / +0.0786 |
| `ds003037_active_vs_sham_rtms` | 22/19 | -0.06% | -1.18% | -0.0209 | -0.59% | -0.034 / -0.086 | -200.9% / 90.7% | +0.1647 / +0.0115 |
| `ds001408_active_vs_sham_nf` | 26/26 | -1.44% | -1.38% | -0.0730 | -1.71% | -0.296 / -0.166 | 26.9% / 70.0% | +0.0686 / +0.0390 |

---

## Audit 4 — Subject-Cluster Permutation Null (`N_perm = 250`) & Exact EBIC Tables

| Suite | Clusters / Rows | Locked Obs $M_3\,\Delta\chi^2$ (Exact-ODE / Lin) | Null Mean | Null 95th | Null 99th | Null Max (Lin / Exact-ODE) | Empirical $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Joint-7** | 134 / 170 | **47.10** (38.92 / 44.74) | 2.70 | 11.89 | 17.46 | 41.42 / 16.18 | **0.00398** |
| **Joint-11** | 172 / 254 | **38.26** (30.07 / 33.53) | 2.95 | 10.94 | 20.76 | 32.40 / 26.91 | **0.00398** |

### Exact EBIC Comparison: Coded Linear Penalty vs. Chen & Chen (2008) Combinatorial Penalty

| Suite | Model | $k$ | $\Delta\chi^2$ | $\Delta\text{BIC}$ | $\Delta\text{EBIC}$ (Coded: $k\ln 5$) | $\Delta\text{EBIC}$ (Chen & Chen: $\ln\binom{5}{k}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Joint-7 LinResp | `M0_Null` | 0 | +0.00 | +0.00 | +0.00 | +0.00 |
| Joint-7 LinResp | `M1_Gain_Only` | 1 | +0.00 | -6.00 | -7.61 | -7.61 |
| Joint-7 LinResp | `M2_Fast_Tag` | 2 | +30.83 | +18.83 | +15.61 | +16.53 |
| Joint-7 LinResp | `M3_STC_Core` | 3 | +47.10 | +29.10 | +24.28 | +26.80 |
| Joint-7 LinResp | `M4_Unified_Sym_STC` | 4 | +47.10 | +23.10 | +16.67 | +21.49 |
| Joint-7 LinResp | `M5_Unified_Directed_STC` | 5 | +47.10 | +17.10 | +9.06 | +17.10 |
| Joint-11 LinResp | `M0_Null` | 0 | +0.00 | +0.00 | +0.00 | +0.00 |
| Joint-11 LinResp | `M1_Gain_Only` | 1 | +0.00 | -6.00 | -7.61 | -7.61 |
| Joint-11 LinResp | `M2_Fast_Tag` | 2 | +22.08 | +10.08 | +6.86 | +7.78 |
| Joint-11 LinResp | `M3_STC_Core` | 3 | +38.26 | +20.26 | +15.43 | +17.96 |
| Joint-11 LinResp | `M4_Unified_Sym_STC` | 4 | +38.26 | +14.26 | +7.82 | +12.65 |
| Joint-11 LinResp | `M5_Unified_Directed_STC` | 5 | +38.26 | +8.26 | +0.21 | +8.26 |

---

## Audit 5 — Participant Baseline-Swap Personalization Test (`n = 211`, Frozen `J11 M3_STC_Core`)

| Arm | $n$ | WB MSE (Own / Swap / Grp) | WB Own vs Swap Diff ($p_{\text{perm}}$) | Tgt Own vs Swap Diff ($p_{\text{perm}}$) | WB Cos (Own / Swap / Grp) | Cos Own vs Swap ($p_{\text{perm}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ds005598_reward_motor` | 36 | 0.05110 / 0.05043 / 0.05024 | +6.65e-04 (1.0000) | +1.02e-03 (1.0000) | -0.1430 / +0.0293 / +0.0609 | -0.1723 (1.0000) |
| `ds005598_visuomotor_rot` | 36 | 0.07842 / 0.07644 / 0.07620 | +1.98e-03 (1.0000) | +2.11e-03 (1.0000) | -0.2217 / +0.0287 / +0.0573 | -0.2504 (1.0000) |
| `ds006693_aOFC_cTBS` | 21 | 0.05223 / 0.05224 / 0.05225 | -1.05e-05 (0.3216) | -1.28e-04 (0.0001) | +0.0458 / -0.0071 / -0.0523 | +0.0529 (0.1291) |
| `ds006693_pOFC_cTBS` | 23 | 0.04231 / 0.04224 / 0.04215 | +6.97e-05 (0.9988) | +2.12e-05 (0.7485) | -0.0516 / +0.0431 / +0.1176 | -0.0947 (0.9962) |
| `ds008064_trd_rtms` | 15 | 0.05814 / 0.05821 / 0.05825 | -7.54e-05 (0.0240) | -1.12e-04 (0.0080) | +0.1099 / +0.0166 / -0.0269 | +0.0933 (0.0010) |
| `ds003037_active_rtms` | 22 | 0.05882 / 0.05865 / 0.05867 | +1.67e-04 (0.9989) | +2.07e-04 (1.0000) | -0.0652 / +0.0239 / +0.0105 | -0.0891 (0.9996) |
| `ds001408_active_nf` | 26 | 0.05809 / 0.05790 / 0.05790 | +1.88e-04 (1.0000) | +5.26e-04 (1.0000) | -0.1020 / +0.0059 / +0.0075 | -0.1080 (1.0000) |
| `ds004021_visuomotor_adapt` | 32 | 0.05120 / 0.05063 / 0.05088 | +5.77e-04 (1.0000) | +9.10e-04 (1.0000) | -0.1395 / -0.0238 / -0.0574 | -0.1157 (1.0000) |
| **POOLED (8 Arms)** | **211** | 0.05710 / 0.05652 / 0.05648 | +5.80e-04 (Wilc $p=0.0000$) | +7.39e-04 (Wilc $p=0.0000$) | -0.0960 / +0.0147 / +0.0192 | -0.1107 (Wilc $p=0.0000$) |
