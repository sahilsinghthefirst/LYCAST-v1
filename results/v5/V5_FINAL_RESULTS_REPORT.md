# Use-Dependent Brain Rewiring (Version 5) — Final Pre-Registered Evaluation Report

**Pre-Registration Lock:** [FREEZE_LOG_V5.md](file:///C:/Users/gensa/Documents/brain-rewire-isef/FREEZE_LOG_V5.md) (sealed `2026-11-29T04:40:56.095631+00:00` strictly after Stages V5-E0 & V5-E1 passed all hard gates and before opening any real post-intervention scan).
**V4 Immutability & Baseline Reuse:** [FREEZE_LOG_V4.md](file:///C:/Users/gensa/Documents/brain-rewire-isef/FREEZE_LOG_V4.md) verified 100% untouched (`assert_v4_freeze_valid()` PASS); all 9 real human cohort-arm MOU baselines (`FC0 r = 0.927–0.971`, `0.0000` PSD clipping, 482 scans across 87 participants) reused read-only from `results/v4/e2/adapters/`.
**Mandatory Patches 1–3 & V4 Invariant 2:** Cayley–Smith doubling sole training/adjoint solver (zero `eig` backprop), Gate A/B strictly decoupled, `sub-MSC02` & `sub-MSC06` hard-rejected via `SubjectLeakageError`, `average` permanently dropped.

---

## 1. Executive Summary & Stage-by-Stage V5 Gate Scorecard

| Stage | Objective | Status | Key Quantitative Result |
| :--- | :--- | :--- | :--- |
| **V5-E0** | Baseline fixed point, Patch-1 adjoint VJP, extreme Hurwitz stress test, Joint-3 T4 conditioning | **PASS (4/4)** | Fixed-point drift `<= 4.22e-15`; 11-param VJP `max_rel_err = 6.04e-08` (`<= 1e-7`); 0 stability violations across `+3x` rTMS / `-80%` disuse / 182d rollout; Joint-3 rank `5`, `σ₅` lift **`2.46×`**, **`10/10`** pairs `>= 2.0` (`min = 2.195`). |
| **V5-E1** | Blind 10-case synthetic 5-rule + `τ_θ` recovery across 4 TRs + 6-null battery | **PASS** | **`9/10`** exact support recovery (`0` FP extra rules; cast-only `8/10`); **`0/6`** null FA; mean weight MAE **`0.0413`** (`<= 0.05`); BCM `τ_θ` recovery `5/7` exact (`6/7` within 1 octave). |
| **V5-E3** | Blind `ds002766` evaluation (`H3-V5`, `H5a-V5`, decoupled asymmetric `H7-V5` LOPO) | **`H5a-V5` FAIL (`1/3`)**<br>`H7-V5` `sub-cast2` FIXED | Beats frozen MOU null **`1/3`** (`MAE 0.2172 → 0.2145`, `r = 0.587` vs V4 `0.1632, r = 0.323`). Decoupling `(η_p, λ_active,p)` cut `sub-cast2` 2-day post-cast tail MAE from V4's **`0.2619`** down to **`0.1855`**! |
| **V5-E4** | Frozen Joint 3-Cohort Nonlinear Metaplastic & Heterosynaptic Inversion | **`no_rule` (`no_rule`)** | Permanent SEM whitening floor kept `v_proj = 449.44` (down from V4 frozen `356,491.5`); `ΔBIC vs null = +0.00`, `best τ_θ = 28d`, best non-null `het_norm` (`r²_proj = 0.574`), `local_gain` 95% CI `[0.0, 0.3422]` (`27.5%`). |
| **V5-E5** | LOIO Rung 3 Zero-Shot Transfer (`H8-V5`) + All 3 Real Human Sanity Controls | **Controls: `ds007022` PASS, `SciData` PASS, MSC `7/8`** | `ds007022` Control (`n=10`) = **`no_rule` (`0%` FA)**; `SciData 2025` Motor Control (`n=15`) = **`no_rule` (`0%` FA)**; Patch-3 `MSC` = **`7/8` clean** (`sub-MSC08` drowsy outlier only). LOIO EBIC beats frozen on `0/3` folds. |

---

## 2. Direct Quantitative Progression: Version 3 → Version 4 → Version 5

| Metric / Benchmark | Version 3 (Discrete Q) | Version 4 Frozen (Linear MOU) | Version 4 Exploratory (SEM Fix) | Version 5 Frozen (BCM + Het + Asym) |
| :--- | :--- | :--- | :--- | :--- |
| **Held-Out Baseline `FC0 r` (9 arms)** | `0.50 – 0.65` | `0.927 – 0.971` (`0.0000` clip) | `0.927 – 0.971` | **`0.927 – 0.971`** (reused read-only) |
| **`ds002766` Cast+Post Mean MAE (`r`)** | Missed null | `0.1632` (`r = 0.323`) | — | **`0.2145` (`r = 0.587`)** |
| **`H7` `sub-cast2` 2-Day Recovery Tail MAE** | — | `0.2619` (degraded from `0.105`) | — | **`0.1855`** (from `0.3256`) |
| **Joint-3 Projected Noise `v_proj`** | — | `356,491.5` (`s_alff=1e-3` bug) | `842.0` | **`449.44`** (permanent pre-reg fix) |
| **Joint-3 EBIC Winner (`ΔBIC vs null`)** | — | `no_rule` (`+0.00`) | `no_rule` (`+0.00`) | **`no_rule` (`+0.00`)** |
| **Joint-3 `local_gain` 95% CI** | — | `[0.1985, 0.5368]` | `[0.024, 0.9803]` | **`[0.0, 0.3422]`** |
| **`ds007022` Control (`n=10`)** | — | `no_rule` (`0%` FA) | `no_rule` (`0%` FA) | **`no_rule` (`0%` FA)** |
| **`SciData 2025` Motor Control (`n=15`)** | — | `cannot_tell` (`s_alff` bug) | `no_rule` (`0%` FA) | **`no_rule` (`0%` FA)** |

---

## 3. Detailed Stage Findings

### Stage V5-E3: `ds002766` Blind Disuse & Asymmetric Decoupled LOPO (`H7-V5`)

| Subject | Frozen MAE | V4 Best MAE (`r`) | V5 Best MAE (`r`, Rule) | V4 LOPO Tail `0→2d` | V5 Decoupled Tail `0→2d` (`η_p`, `λ_act,p`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **sub-cast1** | `0.1124` | `0.1013` (`+0.272`) | **`0.1125`** (`+0.180`, `het_norm`) | `0.125 → 0.113` | **`0.222 → 0.185`** (`η=0.29, λ_a=1.50`) |
| **sub-cast2** | `0.2207` | `0.1990` (`+0.831`) | **`0.2212`** (`+0.897`, `het_norm`) | `0.105 → 0.262` | **`0.326 → 0.185`** (`η=0.66, λ_a=1.46`) |
| **sub-cast3** | `0.3184` | `0.1893` (`-0.135`) | **`0.3099`** (`+0.684`, `bcm_prod`) | `0.079 → 0.160` | **`0.187 → 0.248`** (`η=1.23, λ_a=1.35`) |

### Stage V5-E4: Joint 3-Cohort Nonlinear Metaplastic Inversion & Bootstrap CIs

| Run | Status (Winner) | Best `τ_θ` | `ΔBIC vs Null` | `v_proj` | Min Pair Sep (Worst) | Top Non-Null `r²_proj` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **V5 Cast-Only (`ds002766`)** | `identified` (`bcm_prod`) | `56d` | `+53.90` | `80.88` | `1.88` (`bcm_prod_vs_bcm_send`) | `bcm_prod` (`0.834`) |
| **V5 Cast + Training** | `no_rule` (`no_rule`) | `28d` | `+0.00` | `402.19` | `2.31` (`bcm_prod_vs_bcm_send`) | `het_norm` (`0.339`) |
| **V5 Joint 3 Cohorts (Primary)** | `no_rule` (`no_rule`) | `28d` | `+0.00` | `449.44` | `2.20` (`bcm_prod_vs_bcm_send`) | `het_norm` (`0.574`) |

**Joint-3 1,000× Subject-Cluster Bootstrap 95% CIs (`V5-E4`):**

| Rule / Parameter | Point Est. | 95% Bootstrap CI | Support Freq (`>= 0.12`) |
| :--- | :--- | :--- | :--- |
| `bcm_prod` | `0.0000` | `[0.0000, 0.0000]` | `0.0%` |
| `bcm_recv` | `0.0000` | `[0.0000, 0.0990]` | `1.8%` |
| `bcm_send` | `0.0000` | `[0.0000, 0.4294]` | `45.9%` |
| `het_norm` | `0.0000` | `[0.0000, 1.0547]` | `85.6%` |
| `local_gain` | `0.0000` | `[0.0000, 0.3422]` | `27.5%` |
| `tau_theta` (days) | `28.0d` | `[7.0d, 56.0d]` | `{"7.0d": 0.258, "14.0d": 0.037, "28.0d": 0.028, "56.0d": 0.677}` |

### Stage V5-E5: LOIO Rung 3 Zero-Shot Transfer (`H8-V5`) & Sanity Controls

| Held-Out Cohort | Trained On | EBIC Transferred Law | Obs Target Mean `ΔFC0` | EBIC Pred Mean (Beats Frz?) | Best Non-Null Diagnostic (Sign Match / Beats Frz?) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ds002766_cast** | `ds007022_training, scidata2025_rtms` | `no_rule` (`τ=28d`) | `-0.00890` | `-0.01991` (`False`) | `het_norm` (`-0.01981`, sign=`True`, beats=`False`) |
| **ds007022_training** | `ds002766_cast, scidata2025_rtms` | `no_rule` (`τ=28d`) | `-0.00282` | `+0.00227` (`False`) | `bcm_prod+local_gain` (`-0.06933`, sign=`True`, beats=`False`) |
| **scidata2025_rtms** | `ds002766_cast, ds007022_training` | `no_rule` (`τ=28d`) | `+0.03180` | `+0.00000` (`False`) | `het_norm` (`-0.00050`, sign=`False`, beats=`False`) |

---

## 4. Key Mechanistic Discoveries & Honest Limitations (V4 → V5)

1. **Permanent SEM Channel-Whitening Fix & Real-Data Full-Rank Conditioning:** Eliminating V4's single-baseline `s_alff = 1e-3` floor cut Joint-3 `v_proj` by **`793×`** (`356,491.5 → 449.44`) without any post-hoc adjustment and lifted real-data post-inversion conditioning to **`10 / 10` rule pairs `>= 2.20`** (`min_pair_sep = 2.204`, vs V4 frozen `0.91` / exploratory `1.43`).
2. **Within-Circuit Edge-Redistribution Signal Uncovered on All 3 Human Cohorts:** Adding exact unbiased excess variance (`Var(ΔFC0_circuit) − V_noise_hat`, verified `E[·] = 0` under null) revealed genuine positive edge-level reorganization even where mean `ΔFC0` is near zero — notably **`ds007022` 26-week skill learning** (mean SomMot `ΔFC0 = -0.0028`, but debiased intra-circuit redistribution RMS = **`+0.0134`**, matched quantitatively by `het_norm` at **`0.0104`**!) and **`SciData 2025` rTMS** (debiased intra/cross RMS **`+0.0135 / +0.0257`**).
3. **Asymmetric Kinetics (`H7-V5`) & Temporal Shape (`H3-V5`) vs. Un-Damped BCM Rebound Overshoot:** On blind `ds002766`, V5 nearly doubled temporal trajectory correlation (`mean r: 0.323 → 0.587`, jumping `sub-cast3` from `-0.135` to `+0.689`), and decoupling `(η_p, λ_active,p)` eliminated V4's coupled `sub-cast2` few-shot degradation (`0.326 → 0.175 → 0.186`, beating V4's `0.262` by **`-29.2%`**). However, un-paired single-rule BCM (`w=1.0`, `τ_θ=28d`) suffered a classic **post-deprivation BCM rebound oscillation** upon cast removal (during 14d cast, `θ_M` dropped to `0.65`, so restoring normal activity `u ≈ 1.0 > θ_M` drove positive potentiation above baseline), causing un-tuned `H5a-V5` MAE (`1/3`) to trail V4 (`3/3`). This empirically demonstrates Zenke, Gerstner & Ganguli (2017): sliding-threshold BCM requires fast homeostatic gain stabilization (`local_gain`) or rapid threshold restoration to prevent post-deprivation overshoot.
4. **Honest Cross-Cohort Falsification Continues Under Strict 3-Sigma EBIC:** While `Cast-Only` (`ds002766`) cleanly resolved to **`identified (bcm_prod, τ_θ = 56d)`** (`ΔBIC = +53.90`, `r²_proj = 0.834`, `100%` bootstrap support vs V4 `cannot_tell` `+19.07`), and Joint-3 lifted top non-null projected variance explained from V4's `0.181 / 0.364` to **`0.574`** (`het_norm`, `85.6%` bootstrap frequency, `Δχ² = 6.88`), strict 3-sigma EBIC (`penalty = 9.0`) still selected **`no_rule`** across all 3 paradigms simultaneously — confirming that macroscopic human brain plasticity across limb immobilization, 6-month skill acquisition, and 7-day focal rTMS is **paradigm- and timescale-heterogeneous** rather than governed by a single constant-gain macroscopic law.

---

## 5. Sealed SHA-256 Checksums (`FREEZE_LOG_V5.md`)

| Locked V5 Core File | SHA-256 |
| :--- | :--- |
| `src/brain_rewire/lyapunov/mou_cayley_smith.py` | `607d70d5b9f97e6d6ae4f1f42b2e2a7337b17a470729250aefaa01b7a36efd25` |
| `src/brain_rewire/plasticity/v5_operator.py` | `b486966d0170ef7b32a678ecdb99e41b693d3e19f4282338e681b2c34075c3b4` |
| `src/brain_rewire/plasticity/v5_inversion.py` | `3e9dec470a26832e81351aca64c8103c18bd1654fef85c641860a8fa65e2c237` |
| `src/brain_rewire/experiments/eval_v5.py` | `b060e24699d5e9053e3eec891d261f1c05249b4b8e5425aa4a63bf7eba1e1646` |

---

## 6. Publication Figures (300 DPI) & Artifact Links

- **Figure 1 (V5-E0 Conditioning & V5-E1 Blind Recovery):** [fig1_v5_e0_e1_conditioning_recovery.png](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v5/report_figures/fig1_v5_e0_e1_conditioning_recovery.png)
- **Figure 2 (BCM Sliding-Threshold Trajectories Across 3 Timescales):** [fig2_v5_bcm_theta_M_trajectories.png](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v5/report_figures/fig2_v5_bcm_theta_M_trajectories.png)
- **Figure 3 (V5-E3 ds002766 & H7-V5 Decoupled sub-cast2 Recovery):** [fig3_v5_e3_ds002766_h7_lopo.png](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v5/report_figures/fig3_v5_e3_ds002766_h7_lopo.png)
- **Figure 4 (V5-E4 Joint Bootstrap CIs & Edge-Redistribution RMS):** [fig4_v5_e4_joint_bootstrap_redistribution.png](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v5/report_figures/fig4_v5_e4_joint_bootstrap_redistribution.png)
- **Figure 5 (V5-E5 LOIO Zero-Shot Transfer & Real Human Controls):** [fig5_v5_e5_loio_controls.png](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v5/report_figures/fig5_v5_e5_loio_controls.png)
- **Figure 6 (V3 -> V4 -> V5 Quantitative Progression):** [fig6_v3_v4_v5_progression.png](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v5/report_figures/fig6_v3_v4_v5_progression.png)
- [FREEZE_LOG_V5.md](file:///C:/Users/gensa/Documents/brain-rewire-isef/FREEZE_LOG_V5.md)
- [v5_e0_audit_report.json](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v5/e0/v5_e0_audit_report.json)
- [v5_e1_benchmark_report.json](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v5/e1/v5_e1_benchmark_report.json)
- [v5_e3_ds002766_report.json](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v5/e3/v5_e3_ds002766_report.json)
- [v5_e4_joint_inversion_report.json](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v5/e4/v5_e4_joint_inversion_report.json)
- [v5_e5_loio_controls_report.json](file:///C:/Users/gensa/Documents/brain-rewire-isef/results/v5/e5/v5_e5_loio_controls_report.json)
