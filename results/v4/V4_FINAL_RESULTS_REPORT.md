# Use-Dependent Brain Rewiring (Version 4) — Final Technical Report

**Pre-Registration Lock:** [FREEZE_LOG_V4.md](file:///C:/Users/gensa/Documents/brain-rewire-isef/FREEZE_LOG_V4.md) (sealed `2026-11-29T01:01:03.804988+00:00` strictly after Stage V4-E2 passed and before unblinding any post-intervention scan; 1 audited data-loading shape amendment `n_cast_w: 14 -> 13` for `sub-cast1`'s 13 cast scans, with zero modifications to hypotheses, metrics, thresholds, or hyperparameters).
**Compute & Verification:** 100% CPU-only (`CUDA_VISIBLE_DEVICES=""`, `OPENBLAS_NUM_THREADS=1` resolving a 378x Windows OpenBLAS thread-thrashing bottleneck); **63 / 63** pytest tests passing (all 46 Version 3 tests + 17 Version 4 tests; Mandatory Patches 1–3 preserved).

---

## 1. Executive Summary & Stage-by-Stage Gate Scorecard

Version 4 tackled both physical failure modes diagnosed in Version 3 Stage E5 — (1) diffusion-tractography transcallosal `C_0` scale attenuation and (2) sub-TR diagonal-`Q` truncation at `TR = 2.2 s` — via a **two-timescale continuous-time Multivariate Ornstein-Uhlenbeck (MOU) Cayley-Smith operator** (`W_t = W_0 ⊙ R_t`, `L_t = diag(L_0) + R_t ⊙ offdiag(L_0)`, `Σ_in,t = diag(s_t) L_t L_t^T diag(s_t)`), while expanding real-data testing to **482 resting-state fMRI scans across 87 real human participants** spanning **3 orthogonal perturbation paradigms** plus **2 independent real-human zero-intervention controls**.

| Stage | Scope / Objective | Gate Status | Quantitative Summary |
| :--- | :--- | :--- | :--- |
| **V4-E0** | MOU Cayley-Smith solver + Live BIDS audit + Joint T4 5-rule conditioning | **PASS (3/3)** | Solver err vs SciPy `1.61e-15` (≤ 1e-13); exact PSD `Q(TR)` across `TR ∈ (1.1, 1.41, 2.0, 2.2) s`; adjoint VJP vs FD `9.49e-10`; Joint-3 `σ₅` lift **`3.51×`** (≥ 2.0×), `10/10` pairs `≥ 3.59` (cast-only had `4/10` `< 2.0`). |
| **V4-E1** | Blind 10-case synthetic multi-intervention 5-rule support recovery (32 subsets, 1,000× bootstrap) | **PASS** | **`9 / 10`** exact support recovery (≥ 9/10; cast-only `8/10`, breaking `receiving+sending` confusion); **`0 / 6`** null false alarms; mean weight MAE **`0.0317`**; `9/9` active 95% CIs exclude `0`. |
| **V4-E2** | Frozen pre-intervention MOU adapters `(J_0, Σ_in,0)` across all 3 real human cohorts + SHA-256 Lock | **PASS (9/9 arms)** | **`0.0000` PSD clipping** across all 9 real cohort-arms (`ds002766` `r = 0.953–0.971`, `Homo MAE = 0.044–0.049`; `ds007022` `r = 0.948–0.968`, `MAE = 0.037–0.043`; `SciData 2025` `r = 0.927–0.940`, `MAE = 0.046–0.060`). Cohort 3 12-DOF EPI→MNI registration `NCC = 0.873`, within-subject `NCC = 0.988`, cross-cohort baseline `FC0 r = 0.812` vs `ds007022`. |
| **V4-E3** | Blind `ds002766` evaluation (`H3-V4`, `H5a-V4`, `H7-V4` LOPO + few-shot `λ_p`) | **`H5a-V4` PASS (`3/3`)**<br>`H3-V4` / `H7-V4` Partial | Active V4 beats frozen MOU null on **all `3/3` subjects** (`MAE 0.217 → 0.163`, `-25%`), restoring realistic late-cast disconnection (`-0.37` vs V3 `-0.08`, empirical `-0.47`) with `< 0.001` off-target drift. `H7-V4` exposed that cast disconnection depth (`η_disuse`) and active post-cast re-use recovery (`λ_recovery`) are decoupled on `sub-cast2`. |
| **V4-E4** | Joint 3-cohort 5-rule inversion for macroscopic law `w*` (Frozen Primary + Exploratory Scale-Fix) | **Honest Empirical Falsification (`no_rule` / `local_gain` CI > 0)** | Pre-registered frozen inversion caught an `s_alff = 1e-3` single-baseline whitening floor (`v_proj = 356,491`); post-freeze exploratory SEM rebalancing dropped `v_proj` 423× to `842` and lifted real-data pairwise separability (`8/10` pairs > 2.0 vs `5/10` cast-only), yet EBIC still returned **`no_rule`** across all 3 cohorts simultaneously. **Homeostatic `local_gain`** was the sole rule with a strictly positive 1,000× bootstrap 95% CI in **both** frozen (`[0.199, 0.537]`, `100%`) and exploratory (`[0.024, 0.980]`, `84.8%`) inversions. |
| **V4-E5** | LOIO Rung 3 Zero-Shot Transfer (`H8-V4`) + Real Human Sanity Controls | **Controls PASS (`ds007022` 0 FA, `SciData` Ctrl 0 FA; MSC 7/8 clean); `H8-V4` Falsified** | Real human perturbations span a **15× amplitude & sign divergence** (14d Cast SM1 `-0.47`, 26w Training SomMot `-0.003`, 7d 10Hz rTMS target `+0.032`), explaining why no single uniform positive connection weight transfers zero-shot across paradigms. Longitudinal `ds007022` Control (`n=10`) & `SciData` Motor Control (`n=15`) both return `no_rule` (`0` FA); Patch-3 MSC (`8` subjects, `MSC02/06` excluded) is `7/8` clean with only known drowsy subject `sub-MSC08` (`ΔSM1 = -0.343`) flagged. |

---

## 2. Real Human Multi-Cohort Corpus (482 Resting-State fMRI Scans, 87 Subjects)

| Cohort | Dataset / DOI | Perturbation Paradigm | TR | Subjects (Parcellated Scans) | Registration / Space |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Cohort 1 (Disuse)** | OpenNeuro `ds002766` (v3.0.2) | 14-day unilateral dominant-arm cast (`pre / cast / post`) | `2.2 s / 1.1 s` | `3` (`152` scans) | Surface CIFTI `32k_fsLR` → Schaefer-200 |
| **Cohort 2 (Skill Training + Null)** | OpenNeuro `ds007022` (v1.1.0, CC0) | 26-week longitudinal Braille (`n=10`), Music (`n=10`), Control (`n=10`) across `ses-pre, ses-0..5` | `1.41 s` | `30` (`190` scans) | fMRIPrep `MNI152NLin2009cAsym` → Volumetric Schaefer-200 |
| **Cohort 3 (Focal Excitatory rTMS)** | SciData 2025 (`10.57760/sciencedb.27771`) | 7-day 10 Hz rTMS (`1,800 pulses/d`): Function-Specific (`n=16`), Hand-Hotspot (`n=15`), Motor Control (`n=15`) | `2.0 s` | `46` (`92` scans) | Pure-Python 12-DOF EPI→MNI (`NCC=0.873`) + 6-DOF `Post→Pre` (`NCC=0.988`) → Schaefer-200 |
| **Sanity Control (Stationary)** | OpenNeuro `ds000224` (v1.0.4, Patch 3) | Stationary repeated resting scans (`sub-MSC02` & `sub-MSC06` hard-rejected) | `2.2 s` | `8` (`48` scans) | Surface CIFTI `32k_fsLR` → Schaefer-200 |

---

## 3. Architectural Breakthrough: Two-Timescale Continuous-Time MOU Bridge (V3 → V4)

Version 3 revealed two physical limitations when transitioning from simulation to real human resting-state fMRI:
1. **Sub-TR diagonal-`Q` truncation:** Fitting discrete `M(2.2 s)` with diagonal noise `Q_0` discarded ~20 ms transcallosal co-fluctuations, capping held-out whole-brain `FC0 r` at `0.50–0.65` and creating `0.21–0.32` baseline homotopic errors.
2. **Additive `C_0` scale attenuation:** Adding `0.4 · C_0 ⊙ (R - 1)` onto tractography-attenuated callosal edges limited late-cast disconnection to `-0.08` (vs empirical `-0.17 to -0.73`).

Version 4 resolves both from first principles:
- **Exact continuous-time inverse on baseline scans:** `J_0 = Re(logm(M(TR))) / TR` and `Σ_in,0 = -(J_0 Σ_0 + Σ_0 J_0^T)` — which proved **naturally strictly positive definite (`0.0000` PSD clipping)** across every single real human cohort and lifted held-out whole-brain `FC0 r` to **`0.927–0.971`** with homotopic MAE **`0.037–0.060`**.
- **Two-timescale multiplicative functional wiring:** Factorizing `L_0 = Σ_in,0^0.5` (unique symmetric SPD square root) and evolving both slow (`W_t = W_0 ⊙ R_t`) and fast sub-TR (`L_t = diag(L_0) + R_t ⊙ offdiag(L_0)`, `Σ_in,t = diag(s_t) L_t L_t^T diag(s_t)`) pathways guarantees exact baseline identity at `R = 1`, strict PSD for arbitrary `R_t`, and full physiological disuse amplitude (`-0.34 to -0.40` without tuning `η` to cast scans!).
- **Patch 1 Preserved:** Differentiable **Cayley-Smith doubling** (`err = 1.61e-15` vs SciPy, VJP `9.49e-10` vs central FD) remains the sole training solver; Hermitian spectral decomposition is strictly post-hoc with explicit tracer rejection.

---

## 4. Key Empirical Discoveries & Honest Limitations

1. **Multi-intervention excitation breaks identifiability ties in theory & simulation, and boosts real-data conditioning:** Jointly stacking unilateral disuse + bilateral training + focal rTMS lifted `σ₅` by `3.51×` in silico (`9/10` exact recovery, breaking cast-only confusion on `receiving+sending`) and raised real-data separable rule pairs (`> 2.0`) from `5/10` (cast-only) to `8/10` (joint-3).
2. **No single uniform macroscopic connection law fits all three human perturbations simultaneously (`V4-E4` & `V4-E5`):** While `ds002766` immobilization triggers massive macroscopic disconnection (`ΔBIC = +19.07`, `L-SM1 ↔ R-SM1` `ΔFC = -0.47`), 26-week Braille/Music skill learning shows near-zero / slightly negative mean resting SomMot change (`-0.0028`, consistent with sparse task-specific pruning/refinement), and 7-day 10 Hz rTMS shows modest positive target facilitation (`+0.0318`). Under strict EBIC parsimony, universal constant-weight connection plasticity is **honestly falsified (`no_rule`)**.
3. **Homeostatic `local_gain` is the sole cross-cohort bootstrap-consistent mechanism:** Across 1,000× subject-cluster bootstrap resamples of all 3 real human cohorts, `local_gain` is the **only** one of the 5 rules whose 95% CI strictly excludes zero in both frozen primary (`[0.199, 0.537]`, `100.0%` support) and scale-corrected exploratory (`[0.024, 0.980]`, `84.8%` support) analyses.
4. **Disuse depth (`η_disuse`) vs active re-use recovery (`λ_recovery`) decoupling (`H7-V4`):** Fitting a single coupled passive relaxation rate `λ_p` to `sub-cast2`'s `-0.731` cast drop drove `λ_p → 0.04` and degraded post-cast recovery predictions (`0.105 → 0.262`), pointing directly to an asymmetric two-rate (`η_disuse ≠ λ_recovery`) or active-reuse plasticity formulation for future work.

---

## 5. Provenance & Artifact Links

- Pre-registration lock & Amendment #1: [FREEZE_LOG_V4.md](file:///C:/Users/gensa/Documents/brain-rewire-isef/FREEZE_LOG_V4.md)
- Stage V4-E0 Audit: [v4_e0_audit_report.json](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v4/e0/v4_e0_audit_report.json)
- Stage V4-E1 Synthetic Benchmark: [v4_e1_benchmark_report.json](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v4/e1/v4_e1_benchmark_report.json)
- Stage V4-E2 Baseline Adapters: [v4_e2_adapters_report.json](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v4/e2/v4_e2_adapters_report.json)
- Stage V4-E3 Blind `ds002766`: [v4_e3_ds002766_report.json](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v4/e3/v4_e3_ds002766_report.json)
- Stage V4-E4 Frozen Joint Inversion: [v4_e4_joint_inversion_report.json](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v4/e4/v4_e4_joint_inversion_report.json)
- Stage V4-E5 Frozen LOIO & Controls: [v4_e5_loio_controls_report.json](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v4/e5/v4_e5_loio_controls_report.json)
- Post-Freeze Exploratory Scale Diagnosis: [v4_exploratory_scale_corrected_report.json](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v4/exploratory/v4_exploratory_scale_corrected_report.json)
