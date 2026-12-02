# Audit 1 — Provenance, Drive Parameters, Protocol Sensitivity & Table 10 Reconciliation

## 1. 12-Cohort Preprocessing & BIDS Provenance

| Cohort | DOI | TR (s) | Enrolled/Proc | QC Pass | Scans | Source Space & Registration | Filtering / Confounds | Motion / QC |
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

## 2. Per-Cohort Drive Parameters (`constants_vary_across_cohorts = True`)

| Cohort | Physics | Sign | Coded Amp | Duration / Duty | #Stim / #Readout Parcels | Discrepancy / Note |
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

## 3. Protocol Discrepancy Sensitivity (Frozen `J11_M3_STC_Core`)

| Cohort | Coded vs Corrected | WB Gain (Coded -> Corr) | Tgt Gain (Coded -> Corr) | Cos WB (Coded -> Corr) | ALFF Gain (Coded -> Corr) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `ds001927_fro_1Hz_rTMS` | 30m -> 20m | +0.991% -> +0.816% (-0.175%) | +0.822% -> +0.870% (+0.048%) | +0.1150 -> +0.1168 | +0.81% -> +1.01% |
| `ds001927_occ_1Hz_rTMS` | 30m -> 20m | -5.593% -> -4.028% (+1.565%) | -5.664% -> -4.075% (+1.589%) | -0.4868 -> -0.4836 | -2.16% -> -1.05% |
| `ds001927_ctr_1Hz_rTMS` | 30m -> 20m | +0.663% -> +0.539% (-0.124%) | +0.233% -> +0.526% (+0.293%) | +0.1057 -> +0.1090 | +0.06% -> +0.75% |
| `ds000201_sleep_deprivation` | 24h -> 3h | -235.32% -> -164.50% (+70.83%) | -235.32% -> -164.50% | -0.3309 -> -0.3444 | +59.24% -> +55.92% (-3.32%) |

## 4. Table 10 11-Fold LOIO Exact Reconciliation

- **eval_winner_ebic**: WB `6/11` (median `+0.08%`), Tgt `8/11` (median `+0.31%`), Redistr `7/11`, Pos WB Cos `7/11` (median `+0.0496`), Union(WB|Tgt|Red) `9/11`
- **eval_M4_Unified_Sym**: WB `7/11` (median `+0.66%`), Tgt `9/11` (median `+0.82%`), Redistr `8/11`, Pos WB Cos `8/11` (median `+0.1148`), Union(WB|Tgt|Red) `10/11`
- **eval_M5_Unified_Directed**: WB `7/11` (median `+0.66%`), Tgt `7/11` (median `+0.31%`), Redistr `8/11`, Pos WB Cos `8/11` (median `+0.1148`), Union(WB|Tgt|Red) `10/11`
