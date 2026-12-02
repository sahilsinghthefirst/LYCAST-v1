# Version 8 — STEP 1 Gate A Audit Report (`V8-E0`, `V8-E0.5`, `V8-E1`, `V8-E2`)

> [!IMPORTANT]
> **STRICT STEP-1 HARD STOP ENFORCED:** Zero post-intervention $\Delta FC_0$, ALFF shifts, or edge-redistribution metrics have been computed on ANY real cohort. `FREEZE_LOG_V8.md` has **NOT** been generated or sealed, and Stages `V8-E3`, `V8-E4`, and `V8-E5` have **NOT** been run. All V4, V5, V6, and V7 freeze locks and source files remain 100% immutable and verified.

## 1. Executive Gate A Scorecard

| Stage | Hard Gate Criterion | Observed Result | Status |
| :--- | :--- | :--- | :---: |
| **V8-E0** Fixed Point & Null | `FP <= 1e-14`, `Null dFC0 == 0.0` | `FP = 2.86e-17`, `Null = 0.0` | **PASS** |
| **V8-E0** 182d Macro Convergence | `rel_err <= 1e-3` (24-ROI & 200-ROI) | `24-ROI = 5.25e-05`, `200-ROI ds007022 = 9.25e-04` | **PASS** |
| **V8-E0** Patch-1 Adjoint VJP | `max_rel_err <= 1e-7` across all 5+1 params | `max_rel_err = 4.16e-08` | **PASS** |
| **V8-E0** Hurwitz & SPD Stress | `max Re(J_t) < 0`, `min eig(Σ_t) > 0` across TR `0.555–3.0 s` | `max Re = -1.8052`, `min Σ = 3.93e-02` | **PASS** |
| **V8-E0.5** Multi-Scale Non-Degeneracy | All 5 horizons `>= 0.005` & `30m/14d in [0.1x, 10x]` | `30m=0.0067`, `1h=0.0442`, `7d=0.0058`, `14d=0.0635`, `182d=0.0069` (`0.10x`) | **PASS** |
| **V8-E0.5** Pulsed Resting-ALFF Hygiene | `|g-1| <= 0.02` & `>= 90%` relax on 7d/182d + cast ALFF stab. | `7d=0.0080` (`93.6%`), `182d=0.0127` (`90.8%`), `14d cast g=+0.529` | **PASS** |
| **V8-E0.5** 26w Redistribution & Rebound | `redistr >= 0.005`, Oja bounds drift, smooth cast rebound | `redistr=0.0055`, Oja `|sgn|`: `0.0114 -> 0.0069`, post-d14 resid `35.9%` | **PASS** |
| **V8-E0.5** Linear Response & Rank-5 J | Frozen `J_0` audit on all focal targets & `rank(J_5) == 5` | `10` focal targets audited (incl. 3 new external); `rank = 5`, `cond = 12.03` | **PASS** |
| **V8-E1** Blind Synthetic Recovery | `>= 7/8` exact, `0/6` null FA, `MAE <= 0.05`, `ρ MAE <= 0.15` | Exact `8/8`, Null FA `0/6`, `MAE = 0.0255` (active `0.0291`), `ρ MAE = 0.0200` | **PASS** |
| **V8-E2** Untouched External Baselines | Every arm `FC0 r >= 0.85`, `Homo MAE <= 0.08`, `PSD clip == 0` | **`5/5`** (`min r = 0.9291`, `max MAE = 0.0527`, `PSD clip = 0.0000`) | **PASS** |

---

## 2. Live Untouched External Cohort Discovery, BIDS Audit & Stage V8-E2 Baselines

Full catalog sweep of OpenNeuro GraphQL (`1,964` public datasets → `116` untouched longitudinal resting-state MRI cohorts with `n >= 12` audited) plus DataCite (`68` OpenNeuro + `20` OSF/Zenodo/Figshare hits), strictly excluding all 12 previously inspected V3–V7 cohorts (`{ds002766, ds007022, SciData27771, ds006693, ds005598, ds008064, ds001927, ds000201, ds000224, ds004024, ds008174, ds004101}`).

### Selected Untouched External Triad (Zero Raw NIfTIs Retained; Zero Post-Scan Peeking)

| Cohort | Paradigm & Public Ground-Truth Arm Structure | TR (s) | QC-Passed Subjects | Held-Out Pre `FC0 r` | Homotopic MAE | PSD Clip | `max Re(J0)` | Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ds003037/active_rtms` | 5Hz_LH_DLPFC_rTMS_2wk_active (`ses-t0_rest`) | 2.0 | `22` | `0.9318` | `0.0504` | `0.0000` | `-0.0810` | **PASS** |
| `ds003037/sham_rtms` | 5Hz_LH_DLPFC_rTMS_2wk_sham (`ses-t0_rest`) | 2.0 | `19` | `0.9291` | `0.0527` | `0.0000` | `-0.0862` | **PASS** |
| `ds001408/active_nf` | RH_T4P4_ILF_EEG_neurofeedback_30min_active (`ses-1preEEG_rest`) | 2.0 | `26` | `0.9553` | `0.0460` | `0.0000` | `-0.0978` | **PASS** |
| `ds001408/sham_nf` | RH_T4P4_ILF_EEG_neurofeedback_30min_sham (`ses-1preEEG_rest`) | 2.0 | `26` | `0.9677` | `0.0459` | `0.0000` | `-0.0990` | **PASS** |
| `ds004021/visuomotor_adapt` | RH_45deg_visuomotor_rotation_adaptation_2day (`ses-01_rest_run-01`) | 2.0 | `32` | `0.9428` | `0.0457` | `0.0000` | `-0.0960` | **PASS** |

*(Additional QC metrics: `ds003037` mean `MNI_NCC = 0.8451`, max `FD = 0.273 mm`, `0` empty parcels, plus `13/14` Sham→Active `ses-t14` open-label crossover subjects; `ds001408` `52/52` passed, mean `MNI_NCC = 0.8757`, max `FD = 0.174 mm`, `0` empty parcels; `ds004021` `32/32` passed across all 6 pre/post-adapt/post-washout rest runs, mean `MNI_NCC = 0.8453`, max `FD = 0.146 mm`, `0` empty parcels. Rejected shortlist documented in `data/v8_parcellated/v8_discovery_audit.json`: `ds001832` unlabelled iTBS sessions, `ds003999` heterogeneous post-stroke cavitation lesions with 16/29 missing lesion labels & no sham, `ds002843` published null Lumosity training, `ds004639` blank README/incomplete participants.tsv.)*

---

## 3. Stage V8-E0: Core Solver, Macro-Cycle Convergence & Patch-1 Adjoint VJP

- **Baseline Fixed Point & Null Identity:** `max(|dz|, |dc|, |dell|, |dtheta_M|, |a-1|) = 2.86e-17 <= 1e-14`; `M0_Null` resting scan `max |dFC0| = 0.0`.
- **2-Stage ETD-Projective 182-Day Pulsed Convergence (`max_days_per_macro = 3.0`):**
  - Synthetic 24-ROI: `rel_err(dFC0) = 5.25e-05`, `rel_err(c) = 1.03e-04`, speedup `1.47x`.
  - Real 200-ROI `ds007022` GROUP baseline: `rel_err(dFC0) = 9.25e-04`, `rel_err(c) = 1.25e-03`, speedup `1.34x`.
- **Patch-1 Reverse-Mode Adjoint VJP (`max_rel_err <= 1e-7` vs. central FD through mixed ETD-Projective pulsed + continuous closed-loop Cayley–Smith rollout):**

| Parameter | Adjoint VJP | Central FD | Relative Error |
| :--- | :---: | :---: | :---: |
| `eta` | `-1.814910e-02` | `-1.814910e-02` | `5.36e-10` |
| `alpha` | `-4.181201e-03` | `-4.181201e-03` | `9.78e-09` |
| `beta` | `-1.170240e-03` | `-1.170240e-03` | `4.16e-08` |
| `gamma` | `8.172177e-02` | `8.172177e-02` | `3.98e-10` |
| `rho` | `1.358379e-02` | `1.358379e-02` | `2.10e-09` |
| `lam_act` | `8.174601e-04` | `8.174601e-04` | `1.13e-08` |

---

## 4. Stage V8-E0.5: Mandatory Pre-Freeze Non-Degeneracy Forward-Physics Audit

Canonical probe vector: `eta=1.25, alpha=2.15, beta=1.1, gamma=1.0, rho=0.75` with audit-selected canonical cellular timescales **`tau_z = 1.0 h`, `tau_c = 7.0 d`, `tau_g = 3.0 h`, `tau_theta = 56.0 d`** (strictly selected from the Spec Section 1.A.4 forward sensitivity grid `(1, 2, 4)h x (7, 14, 28)d x (3, 6, 12)h` on frozen baselines only — eliminating both V7's 1h freeze and `tau_g=6h` 182d resting-state rebound).

### A. Five-Horizon Responsiveness & Resting-ALFF Hygiene Table

| Horizon & Frozen Baseline | Protocol | Target `|ΔFC₀|` | Signed `ΔFC₀` | Redistr. RMS | Active Peak `|g−1|` | Scan `|g−1|` | `g` Relax % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `30min_rTMS_ds001927_fro` | 30 min active (frozen-J0 linear response) + 10 min rest | `0.0067` | `+0.0067` | `0.0025` | `0.0328` | `0.0294` | `active scan` |
| `1h_motor_ds005598` | 60 min active + 15 min rest | `0.0442` | `+0.0442` | `0.0191` | `0.1019` | `0.0981` | `active scan` |
| `7d_daily_rTMS_SciData2025` | 7 x (45 min active + 23.25 h rest) | `0.0058` | `+0.0058` | `0.0032` | `0.1249` | `0.0080` | `93.6%` |
| `14d_continuous_cast_ds002766` | 14 d continuous 24/7 disuse (duty=1.0) | `0.0635` | `+0.0095` | `0.0713` | `0.5292` | `0.5292` | `active scan` |
| `182d_pulsed_training_ds007022` | 182 x (1 h active + 23 h rest, bilateral hand[9]=+0.42 in SomMot[35]) | `0.0069` | `-0.0069` | `0.0055` | `0.1391` | `0.0127` | `90.8%` |

### B. Forward Timescale Sensitivity Grid (`{1,2,4}h × {7,14,28}d × {3,6,12}h`, Frozen Baselines Only)

| `tau_z` (h) | `tau_c` (d) | `tau_g` (h) | `30m |ΔFC₀|` | `7d |ΔFC₀|` | `14d |ΔFC₀|` | `182d |ΔFC₀|` | `182d Redistr` | `30m/14d` | `182d g_rest` | Non-Deg Pass |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` **(Selected)** | `7` | `3` | `0.0067` | `0.0058` | `0.0635` | `0.0069` | `0.0054` | `0.10x` | `0.0109` | **PASS** |
| `1` | `7` | `6` | `0.0077` | `0.0060` | `0.0635` | `0.0095` | `0.0078` | `0.12x` | `0.0129` | **PASS** |
| `1` | `7` | `12` | `0.0083` | `0.0055` | `0.0634` | `0.1487` | `0.0827` | `0.13x` | `0.3341` | FAIL |
| `1` | `14` | `3` | `0.0066` | `0.0035` | `0.0598` | `0.0066` | `0.0052` | `0.11x` | `0.0103` | FAIL |
| `1` | `28` | `3` | `0.0066` | `0.0017` | `0.0568` | `0.0066` | `0.0052` | `0.12x` | `0.0104` | FAIL |
| `2` | `7` | `3` | `0.0034` | `0.0056` | `0.0635` | `0.0051` | `0.0037` | `0.05x` | `0.0077` | FAIL |
| `2` | `14` | `6` | `0.0043` | `0.0035` | `0.0597` | `0.0061` | `0.0045` | `0.07x` | `0.0080` | FAIL |
| `4` | `7` | `3` | `0.0015` | `0.0056` | `0.0636` | `0.0044` | `0.0031` | `0.02x` | `0.0068` | FAIL |
| `4` | `28` | `12` | `0.0024` | `0.0009` | `0.0568` | `0.0058` | `0.0040` | `0.04x` | `0.0080` | FAIL |

### C. A Priori Frozen-$J_0$ Linear-Response Audit ($\Delta x_{\text{lin}} = -J_0^{-1} b_{\text{stim}}$)

| Focal Target Cohort | `b` Pol | Target Nodes | Mean `Δx` (Tgt / Circ) | Off-Tgt Opp-Sign % | 30m Signed `ΔFC₀` (LinResp / Direct) | 30m `|ΔFC₀|` (LinResp / Direct) | Whole-Brain Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ds006693_aOFC_cTBS` | `-1` | `2` (`4` circ) | `-0.896` / `-0.484` | `23.7%` | `-0.0053` / `-0.0058` | `0.0053` / `0.0058` | `0.755` |
| `ds006693_pOFC_cTBS` | `-1` | `1` (`5` circ) | `-1.000` / `-0.186` | `69.8%` | `+0.0019` / `-0.0010` | `0.0021` / `0.0012` | `0.572` |
| `scidata2025_rtms` | `+1` | `6` (`6` circ) | `+0.934` / `+0.934` | `53.6%` | `+0.0501` / `+0.0469` | `0.0501` / `0.0469` | `0.942` |
| `ds001927_fro_1Hz_rTMS` | `-1` | `1` (`12` circ) | `-1.000` / `+0.029` | `71.9%` | `+0.0060` / `+0.0003` | `0.0060` / `0.0013` | `0.533` |
| `ds001927_occ_1Hz_rTMS` | `-1` | `3` (`12` circ) | `-0.906` / `-0.057` | `89.8%` | `+0.0046` / `-0.0002` | `0.0051` / `0.0014` | `0.474` |
| `ds001927_ctr_1Hz_rTMS` | `-1` | `5` (`5` circ) | `-0.963` / `-0.963` | `54.4%` | `-0.0076` / `-0.0088` | `0.0076` / `0.0088` | `0.455` |
| `ds008064_trd_rtms` | `+1` | `3` (`12` circ) | `+0.936` / `+0.156` | `47.7%` | `+0.0001` / `+0.0021` | `0.0077` / `0.0054` | `0.902` |
| `v8_ext_ds003037/active_rtms` | `+1` | `2` (`12` circ) | `+0.969` / `-0.037` | `76.3%` | `-0.0081` / `-0.0031` | `0.0089` / `0.0041` | `0.901` |
| `v8_ext_ds001408/active_nf` | `+1` | `7` (`7` circ) | `+0.926` / `+0.926` | `31.6%` | `+0.0236` / `+0.0215` | `0.0236` / `0.0215` | `0.918` |
| `v8_ext_ds004021/visuomotor_adapt` | `+1` | `14` (`14` circ) | `+0.788` / `+0.788` | `55.9%` | `+0.0274` / `+0.0399` | `0.0275` / `0.0399` | `0.904` |

- **Full-Rank 5-Parameter `M5_Unified_Directed_STC` Jacobian:** `rank = 5 / 5`, singular values = `[1269.661, 742.5663, 337.0183, 120.1666, 105.5234]`, condition number = `12.03`.

---

## 5. Stage V8-E1: Blind Closed-Loop STC Synthetic Recovery & Null Battery

- **Exact Nested Model Recovery:** `8/8` (Gate `>= 7/8`)
- **Null False Alarm Battery:** `0/6` (Gate `0/6`)
- **Mean Parameter MAE (`eta, alpha, beta, gamma`):** `0.0255` across all 8 cases / `0.0291` across 7 active cases (Gate `<= 0.05`)
- **Directed Asymmetry `rho` MAE (M5 cases):** `0.0200` (Gate `<= 0.15`)

| Synthetic Ground-Truth Case | True Model | Selected (`winner_ebic`) | Exact Match | True `(η, α, β, γ, ρ)` | Recovered `(η, α, β, γ, ρ)` | Case MAE |
| :--- | :--- | :--- | :---: | :--- | :--- | :---: |
| `v8_case_01` | `M0_Null` | `M0_Null` | **PASS** | `(0.00, 0.00, 0.00, 0.00, 0.50)` | `(0.00, 0.00, 0.00, 0.00, 0.50)` | `0.0000` |
| `v8_case_02` | `M1_Gain_Only` | `M1_Gain_Only` | **PASS** | `(0.00, 0.00, 0.00, 0.85, 0.50)` | `(0.00, 0.00, 0.00, 0.85, 0.50)` | `0.0007` |
| `v8_case_03` | `M2_Fast_Tag` | `M2_Fast_Tag` | **PASS** | `(1.10, 0.00, 0.00, 0.80, 0.50)` | `(1.11, 0.00, 0.00, 0.79, 0.50)` | `0.0051` |
| `v8_case_04` | `M3_STC_Core` | `M3_STC_Core` | **PASS** | `(1.05, 2.20, 0.00, 0.80, 0.50)` | `(1.06, 2.19, 0.00, 0.80, 0.50)` | `0.0045` |
| `v8_case_05` | `M4_Unified_Sym_STC` | `M4_Unified_Sym_STC` | **PASS** | `(1.05, 2.30, 1.00, 0.80, 0.50)` | `(1.06, 2.25, 0.99, 0.80, 0.50)` | `0.0191` |
| `v8_case_06` | `M5_Unified_Directed_STC` | `M5_Unified_Directed_STC` | **PASS** | `(1.10, 2.40, 1.00, 0.80, 0.15)` | `(1.09, 2.55, 1.10, 0.80, 0.17)` | `0.0650` |
| `v8_case_07` | `M5_Unified_Directed_STC` | `M5_Unified_Directed_STC` | **PASS** | `(1.10, 2.40, 1.00, 0.80, 0.85)` | `(1.08, 2.48, 0.87, 0.80, 0.83)` | `0.0594` |
| `v8_case_08` | `M5_Unified_Directed_STC` | `M5_Unified_Directed_STC` | **PASS** | `(1.00, 2.50, 1.35, 0.80, 0.80)` | `(0.97, 2.50, 1.51, 0.80, 0.83)` | `0.0499` |

---

## 6. Diagnostic Figures (300 DPI)

1. `results/v8/step1_figures/fig_s1_nondegeneracy_multiscale.png` — Five-horizon responsiveness, pulsed resting-ALFF relaxation vs. continuous cast stabilization, 26-week redistribution + Oja ablation, and `ds002766` post-cast rebound.
2. `results/v8/step1_figures/fig_s1_linear_response_J0.png` — Frozen-$J_0$ linear-response physics (`-J_0^{-1} b_stim`) across all focal targets including newly ingested `ds003037`, `ds001408`, and `ds004021`.
3. `results/v8/step1_figures/fig_s1_e1_recovery_and_external_baselines.png` — `V8-E1` blind parameter recovery & `0/6` null FA scorecard alongside `V8-E2` untouched external baseline validation (`5/5 PASS`).

---

## 7. Step-1 Hard Stop Confirmation & Readiness for Step 2

- `FREEZE_LOG_V4.md`, `FREEZE_LOG_V5.md`, `FREEZE_LOG_V6.md`, `FREEZE_LOG_V7.md`: **100% intact & verified.**
- `FREEZE_LOG_V8.md`: **NOT CREATED (awaiting explicit human PI authorization for Step 2 SHA-256 lock + unblinding).**
- Real post-intervention scans (`ds003037`, `ds001408`, `ds004021`, and all prior cohorts): **ZERO post-intervention ΔFC₀, ALFF, or redistribution computations executed in Step 1.**
