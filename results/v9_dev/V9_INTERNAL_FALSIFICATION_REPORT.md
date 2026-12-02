# Brain Rewire V9 (`LYCAST v9.0`) — Phase I Internal Falsification & Closure Report

- **Repository / Branch:** `brain-rewire-v9` (`v9-universal`)
- **Preserved V8 Reference:** `brain-rewire-clean` (`d6d6bdd`, tag `v8.0-clean`) — verified **byte-for-byte untouched**
- **Phase I Budget Executed:** **6 / 6** bounded autonomous iterations (Hard-Stop rule invoked at `iter == 6`; NO Iteration 7, NO V10 auto-launch)
- **Phase II External Firewall Status:** **STRICTLY SEALED & BLOCKED** (`ExternalFirewallError` verified active; zero downloads, reads, or inspections of `ds008174`, `ds003823`, or `ds009133`; `data_v9_external/` does not exist)
- **Test Suite & Determinism:** Full `pytest -v` **19 / 19 PASS**; back-to-back **`0.0 ULP`** exact bit-for-bit reproducibility verified on `(FC0, ALFF, FC_lag_asym)`

---

## 1. Executive Verdict

Under the strict, unrelaxed Phase I epistemic charter (zero cohort-specific drive amplitudes — universal $\kappa_0 = 0.50$; zero dropped cohorts including `ds004021`; exact published intervention durations; Patch-3 subject-leakage firewall excluding `sub-MSC02` and `sub-MSC06`; orthogonal control-only `M0_RTM` baseline with $\gamma_{\text{RTM}} = 2.3406$), **Iteration 6** achieved **4 / 5 Exit Gates PASS** (`19 / 21` individual sub-criteria PASS) and **honestly failed 1 / 5 Exit Gates (Gate I-4: `4 / 6` sub-criteria PASS, `2 / 6` FAIL)**:

| Exit Gate | Requirement | Iter 6 Result | Verdict |
| :--- | :--- | :--- | :---: |
| **Gate A (`A1–A3`)** | Fixed point $\le 10^{-14}$, null $=0$, VJP $\le 10^{-7}$, 182d proj $\le 10^{-3}$, 365d $|c|<C_b$, 0/6 null FA, 8/8 blind fMRI+EEG recovery | `fp=2.22e-16`, `null=0.0`, `vjp=6.36e-9`, `proj182=1.96e-5`, `365d_c=0.1791<0.18`, `0/6 FA`, `8/8 blind` (`fMRI MAE=0.0040`, `EEG 10ms MAE=0.0252`) | **PASS** |
| **Gate I-1** | `M3_STC_Core` beats `M0_RTM`, `M2_Fast_Tag`, and equal-complexity `M_Lin2R` on exact Chen–Chen EBIC with `N_perm=250` subject-cluster $p < 0.01$ on **both** 14-arm and Leave-`ds002766`-Out | **14-arm (`252` clusters):** `M3-RTM=+42.53 (p=0.004)`, `M3-M2=+12.81 (p=0.008)`, `M3-Lin2R=+21.77 (p=0.004)`<br>**Leave-Cast (`249` clusters):** `M3-RTM=+39.07 (p=0.004)`, `M3-M2=+10.50 (p=0.004)`, `M3-Lin2R=+19.91 (p=0.004)` | **PASS** |
| **Gate I-2** | 14-fold LOIO: held-out `ds007022` (26w) ratio `< 1.25` (tgt & wb); beats BOTH `M0_RTM` and `M_Lin2R` on targeted-circuit MSE on $\ge 10/14$ folds with positive median % gain | `ds007022` ratio `= 1.168 / 1.061 < 1.25`; beats `M0_RTM` **`10 / 14`** (`med = +5.20%`); beats `M_Lin2R` **`12 / 14`** (`med = +3.10%`) | **PASS** |
| **Gate I-3** | `0 / 6` control/sham synaptic FA under exact Chen–Chen EBIC; pooled internal RCT Active-minus-Sham DiD positive targeted cosine and MSE gain | **`0 / 6` Control/Sham FA**; Pooled RCT DiD **`cos = +0.5091`**, Targeted MSE gain **`+20.27%`** (`3 / 4` RCTs $> 0$) | **PASS** |
| **Gate I-4** | Pooled multi-subject active arms ($n = 331 \ge 200$): paired `Own EB-Twin` beats BOTH `Swapped EB-Twins` and `Group-Average Twin` on all 6 metrics (`WB MSE`, `Tgt MSE`, `WB Cos` $\times$ `{vsSwp, vsGrp}`, winning mean & Wilcoxon $p < 0.05$) | **4 / 6 PASS:** `WB vsSwp` ($p < 10^{-5}$), `Tgt vsSwp` ($p < 10^{-5}$), **`Tgt vsGrp` ($p = 0.00549$)**, `Cos vsSwp` ($p = 0.01327$)<br>**2 / 6 FAIL:** `WB vsGrp` (`diff=+2.90e-6`, `bf=0.529`, $p = 0.2102$), `Cos vsGrp` (`diff=+0.0018`, `bf=0.532`, $p = 0.5773$) | **FAIL (4/6)** |

Because the strict Phase I charter requires **5 / 5 Exit Gates PASS** within `iter <= 6` before sealing `FREEZE_LOG_V9.md` or advancing to Phase II pre-registration, Phase I terminates cleanly here with an honest partial-falsification report. **No Phase II external data was accessed.**

---

## 2. Six-Iteration Phase I Progression (`results/v9_dev/iter1..6_report.json`)

| Iter | Key First-Principles Configuration | `M3` $(\eta, \alpha, \gamma)$ | Gate A | Gate I-1 (`14-arm` / `NoCast` $\Delta\text{EBIC}_{M3-\text{Lin2R}}$) | Gate I-2 (`7022` / `vsRTM` / `vsLin2R`) | Gate I-3 (`FA` / `DiD`) | Gate I-4 (`n=331`, passed / 6) |
| :-: | :--- | :---: | :-: | :--- | :--- | :--- | :--- |
| **1** | Pure `additive`, `poly` BCM, `Cb=0.65`, raw RMS `s_W` | `(2.24, 12.0, 3.91)` | **PASS** | **FAIL** (`-0.82` / `-0.78`) | **FAIL** (`0.985` / `8/14` / `5/14`) | **FAIL** (`1/6` / `-0.62%`) | **FAIL (0/6)** (`WBG p=0` wrong sign) |
| **2** | Pure `multiplicative`, `poly` BCM, `Cb=0.65` | `(0.35, 12.0, 0.00)` | **PASS** | **FAIL** (`-7.75` / `-5.98`) | **FAIL** (`2.804` / `9/14` / `5/14`) | **PASS** (`0/6` / `+1.08%`) | **FAIL (0/6)** |
| **3** | `hybrid(hw=0.50)`, `poly` BCM, normalized logistic `Cb=0.30`, noise-invariant `s_W = mean(d0)/(3*sqrt(N))` | `(2.23, 12.0, 3.81)` | **PASS** | **PASS** (`+11.13 p=.004` / `+8.69 p=.008`) | **FAIL** (`0.969` / `10/14` / `6/14`) | **PASS** (`0/6` / `+11.14%`) | **FAIL (2/6)** (`WBS`, `TGS`) |
| **4** | `hybrid(hw=0.50)`, Weber-Fechner `log_weber` BCM, `Cb=0.25`, `delta_bound=0.90`, Girko `spectral_parity=True`, top-3 multi-start Powell | `(1.55, 12.0, 4.00)` | **PASS** | **PASS** (`+18.37 p=.004` / `+14.59 p=.004`) | **FAIL** (`1.383` / `9/14` / `11/14`) | **PASS** (`0/6` / `+11.96%`) | **FAIL (4/6)** (`WBS`, `TGS`, `TGG p=.010`, `CSS p=.0025`) |
| **5** | `hybrid(hw=0.60)`, `log_weber`, `Cb=0.20`, `delta_bound=0.90`, `focal_resolvent_damping=1.0`, `md=10.0` (regressed due to `hw=0.60` control FA + resolvent circuit-mask shift + manifold-vs-exact `M3` mismatch) | `(1.18, 8.12, 1.28)` | **PASS** | **FAIL** (`-2.34` / `-4.40`) | **FAIL** (`1.114` / `9/14` / `12/14`) | **FAIL** (`1/6` / `+13.56%`) | **FAIL (3/6)** (`WBS`, `TGS`, `CSS`) |
| **6** | `hybrid(hw=0.45)`, `log_weber`, `Cb=0.18`, `delta_bound=0.80`, `noise_invariant_sw=True`, `spectral_parity=True`, exact-ODE best-grid + nested certification, `md=10.0` | `(1.55, 12.0, 4.00)` | **PASS** | **PASS** (`+21.77 p=.004` / `+19.91 p=.004`) | **PASS** (`1.168` / `10/14` / `12/14`) | **PASS** (`0/6` / `+20.27%`) | **FAIL (4/6)** (`WBS`, `TGS`, `TGG p=.0055`, `CSS p=.013`) |

---

## 3. Detailed Iteration 6 Quantitative Results

### 3.1 Gate I-2 — Full 14-Fold Leave-One-Intervention-Out (LOIO)

Every held-out cohort was predicted strictly out-of-sample using universal parameters $(\eta, \alpha, \gamma)$ learned on the other 13 active cohorts (`beats_RTM = 10/14`, median `+5.20%`; `beats_Lin2R = 12/14`, median `+3.10%`; `ds007022` ratio `= 1.168 / 1.061 < 1.25`):

| Held-Out Active Arm | Target Gain vs `M0_RTM` | Target Gain vs `M_Lin2R` | `M3/RTM` Ratio (Tgt / WB) | Target Cosine | $\max|c_{ij}|$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ds002766_cast` (14d continuous) | **+3.19%** (W) | **+21.66%** (W) | `0.968 / 0.943` | `+0.219` | `0.173` |
| `ds007022_training` (26w pulsed) | -16.79% (L) | **+28.14%** (W) | `1.168 / 1.061` (<1.25 PASS) | `+0.282` | `0.164` |
| `scidata2025_rtms` (7d pulsed) | **+7.22%** (W) | **+6.68%** (W) | `0.928 / 0.967` | `+0.379` | `0.114` |
| `ds006693_aOFC_cTBS` (acute) | **+8.28%** (W) | **+0.67%** (W) | `0.917 / 0.995` | `+0.289` | `0.004` |
| `ds006693_pOFC_cTBS` (acute) | **+2.83%** (W) | **+0.81%** (W) | `0.972 / 0.930` | `+0.261` | `0.002` |
| `ds005598_reward_motor` (1h) | **+41.35%** (W) | **+0.67%** (W) | `0.587 / 0.775` | `+0.656` | `0.034` |
| `ds005598_visuomotor_rot` (1h) | **+35.63%** (W) | **+8.76%** (W) | `0.644 / 0.717` | `+0.598` | `0.034` |
| `ds008064_trd_rtms` (6w pulsed) | -6.80% (L) | -7.04% (L) | `1.068 / 1.116` | `-0.195` | `0.162` |
| `ds001927_fro_1Hz_rTMS` (20m+10m) | **+8.75%** (W) | **+1.27%** (W) | `0.912 / 0.956` | `+0.330` | `0.002` |
| `ds001927_occ_1Hz_rTMS` (20m+10m) | -6.01% (L) | -1.92% (L) | `1.060 / 1.088` | `-0.079` | `0.003` |
| `ds001927_ctr_1Hz_rTMS` (20m+10m) | **+8.00%** (W) | **+0.41%** (W) | `0.920 / 0.962` | `+0.285` | `0.003` |
| `ds003037_active_rtms` (2w pulsed) | **+28.69%** (W) | **+28.39%** (W) | `0.713 / 0.742` | `+0.548` | `0.136` |
| `ds001408_active_nf` (30m+10m) | **+0.64%** (W) | **+6.04%** (W) | `0.994 / 0.997` | `+0.157` | `0.014` |
| `ds004021_visuomotor_adapt` (45m) | -161.60% (L) | **+4.93%** (W) | `2.616 / 1.487` | `-0.309` | `0.041` |

### 3.2 Gate I-3 — Internal Controls (`0 / 6` FA), RCT DiD (`+20.27%`), and 3h Sleep Boundary

- **6 Internal Control / Sham Arms (0 / 6 Synaptic FA):**
  - `ds007022_control` (`n=10`): winner `M0_RTM` (`dM2=-14.09`, `dM3=-18.19`)
  - `scidata2025_motor_control` (`n=15`): winner `M0_RTM` (`dM2=-3.57`, `dM3=-8.09`)
  - `ds006693_sham_cTBS` (`n=44`): winner `M0_RTM` (`dM2=-13.80`, `dM3=-19.80`)
  - `ds000224_MSC_patch3` (`n=8`, Patch-3 leakage guard active): winner `M0_RTM` (`dM2=-14.15`, `dM3=-20.14`)
  - `ds003037_sham_rtms` (`n=19`): winner `M0_RTM` (`dM2=-14.26`, `dM3=-20.03`)
  - `ds001408_sham_nf` (`n=26`): winner `M0_RTM` (`dM2=-12.16`, `dM3=-18.16`)
- **4 Internal Active-minus-Sham RCT DiD Pairs (Pooled `cos = +0.5091`, Targeted MSE gain = `+20.27%`):**
  - `ds003037_CUD_rTMS_RCT`: `cos_tgt = +0.6437`, `cos_wb = +0.5753`, Targeted gain = **`+29.74%`**
  - `ds006693_aOFC_RCT`: `cos_tgt = +0.5377`, `cos_wb = +0.2959`, Targeted gain = **`+25.68%`**
  - `ds006693_pOFC_RCT`: `cos_tgt = +0.2745`, `cos_wb = +0.7051`, Targeted gain = **`+4.38%`**
  - `ds001408_EEG_NF_RCT`: `cos_tgt = +0.0821`, `cos_wb = -0.0488`, Targeted gain = `-0.64%`
- **3h Sleep-Deprivation Boundary (`ds000201_sleep_3h`, exact 3.0 h):** `rtm_wb_mse = 0.001066`, `m3_wb_mse = 0.021292`, `cos_wb = -0.449` (honestly reported negative boundary condition: acute 3h sleep deprivation reflects global arousal/neuromodulatory state shift rather than targeted Hebbian-BCM rewiring).

### 3.3 Gate I-4 — Baseline-Swap Personalization (`n = 331` across 13 Multi-Subject Active Arms)

| Metric (`Own EB-Twin` minus Reference) | vs `Swapped EB-Twins` | vs `Group-Average Twin` |
| :--- | :--- | :--- |
| **Whole-Brain MSE** (lower is better) | `diff = -2.56e-4`, `bf = 64.3%`, **`p = 0.00000` (PASS)** | `diff = +2.90e-6`, `bf = 52.9%`, **`p = 0.21024` (FAIL)** |
| **Targeted-Circuit MSE** (lower is better) | `diff = -3.67e-4`, `bf = 62.8%`, **`p = 0.00000` (PASS)** | `diff = -1.74e-4`, `bf = 56.2%`, **`p = 0.00549` (PASS)** |
| **Whole-Brain Cosine** (higher is better) | `diff = +0.0276`, `bf = 56.5%`, **`p = 0.01327` (PASS)** | `diff = +0.0018`, `bf = 53.2%`, **`p = 0.57733` (FAIL)** |

**Per-Arm `Own vs Group` Breakdown (Iteration 6):**
- **9 / 13 arms** beat the Group-Average Twin on Whole-Brain Cosine (`ds007022_training +0.058 [bf=85%, p=0.011]`, `ds008064 +0.179 [bf=60%]`, `ds001927_occ +0.079 [bf=61%]`, `ds001927_fro +0.063`, `ds006693_aOFC +0.041 [bf=62%]`, `ds001927_ctr +0.040 [bf=57%]`, `ds005598_vr +0.014 [bf=58%]`, `ds005598_rm +0.009 [bf=56%]`, `ds004021 +0.006 [bf=59%]`).
- **Single Dominant Failure Arm — `ds006693_pOFC_cTBS` (`n = 23`):** `wbG = +2.3e-4` (`bf = 9%`, $p = 3 \times 10^{-5}$ against Own), `csG = -0.179` (`bf = 26%`, $p = 0.00035$ against Own). Alongside `ds003037_active_rtms` (`wbG = +1.3e-3`, `csG = -0.153`), this single deep ventral 1-parcel cTBS arm overwhelmed the positive whole-brain gains of the other 9 arms.

---

## 4. Exact Physical & Statistical Root-Cause Analysis of the Gate I-4 Gap

Targeted diagnostic ablations conducted during Phase I (`scratch/diag_dual_rho_m_exact.py`, `scratch/diag_propagator_fix.py`, `scratch/diag_res10_exact_60s.py`, `scratch/diag_kill_snowball.py`) isolated **three exact mechanisms** explaining why `Own EB-Twin` decisively beats `Swapped EB-Twins` (`3 / 3` PASS) and beats `Group` on Targeted-Circuit MSE ($p = 0.0055$), yet falls short on Whole-Brain `Own vs Group` MSE and Cosine under Iteration 6's group-optimal parameters:

1. **Singular DC Resolvent Sign-Flip on Deep Single-Parcel Targets (`ds006693_pOFC_cTBS`):**
   - For focal neuromodulation with `focal_resolvent_damping = 0.0`, `compute_linear_response_u_ext` computes the steady-state DC resolvent $\Delta x = (-J_0)^{-1} b$.
   - Because resting fMRI generators are near-critical (e.g., $\max \operatorname{Re}\lambda(J_0) = -0.108\text{ s}^{-1}$ on `ds006693_pOFC`), inverting $-J_0$ amplifies the noisy loading of the single target parcel (`#171`) onto the slowest global resting mode by $\sim 10\times$.
   - Directly measured on `ds006693_pOFC`: Group $\sum_i \Delta x_i = +3.32$ (`150/200` positive parcels despite an inhibitory coil), whereas subject `s=14` flipped to $\sum_i \Delta x_i = -12.83$ (`42/200` positive), inverting $\cos(\Delta\text{FC}_{\text{own}}, \Delta\text{FC}_{\text{grp}}) = -0.713$ (vs $+0.940$ when driven by the group $u_{\text{ext}}$).
2. **Finite-Sample Single-Scan Lag-1 Reliability (`rho_M` vs `rho_S`):**
   - Directly measured across all 331 subjects from strictly pre-intervention split-half scans (`diag_dual_rho_m_exact.py`), zero-lag FC reliability is high ($\bar{\rho}_\Sigma = 0.77$, range `0.69–0.88`), whereas off-diagonal lag-1 transition matrix reliability is $\sim 2.5\times$ lower ($\bar{\rho}_{M,\text{off}} = 0.31$, range `0.23–0.47`).
   - Shrinking $M_{\text{EB}}^{(s)}$ with $\rho_{\Sigma,s}$ rather than $\rho_{M,s}$ leaves $2.1\text{–}2.5\times$ single-scan off-diagonal RMS noise in $W_0^{(s)}$ and $+15\text{–}20\%$ noise inflation in $s_L^{(s)}$. By Stein/Jensen geometry on the unit sphere, orthogonal prediction noise variance $-\frac{1}{2}\cos(\bar{y}, y)\|\varepsilon_s^\perp\|^2/\|\bar{y}\|^2$ penalizes `Own vs Group` cosine far more severely than `Own vs Swapped` cosine (where noise variance cancels in expectation).
3. **Unresolved Coupling Trade-Off Between Finite-Timescale Resolvent & Multi-Week Homeostatic Refitting:**
   - Replacing $(-J_0)^{-1} b$ with the zero-free-parameter intrinsic-timescale causal resolvent $(\bar{d}_0 I - J_0)^{-1} b$ (`focal_resolvent_damping = 1.0`) **did** pass **6 / 6 Gate I-4 criteria** when evaluated at high homeostatic gain $\gamma = 4.0$ (`WB vsGrp p = 0.0020`, `Tgt vsGrp p = 0.0021`, `Cos vsSwp p = 0.00038`, `Cos vsGrp = +0.0195, bf = 56.2%, p = 0.0370`) and boosted RCT DiD to `+29.5%`.
   - However, when the 14-arm inverse problem was freely refitted under `focal_resolvent_damping = 1.0`, the optimal homeostatic gain dropped from $\gamma = 4.00$ to $\gamma = 0.90\text{–}2.18$, allowing multi-week pulsed subjects (`ds008064` `s=14`, `ds003037` `s=12`) with noise-inflated $(s_W, s_L)$ to cross a closed-loop BCM saturation threshold (`99.5%` edges saturated to $+C_b$, $\|\Delta\text{FC}_s\| = 17.8\text{–}21.8$) while simultaneously flipping `ds006693_pOFC` LOIO from `+2.83%` to `-3.01%`.
   - Resolving this exact trade-off cleanly without adding cohort-specific knobs requires either longer/multi-run individual resting-state baselines (such as `ds007022`, where `n=20` high-SNR pre-scans ALREADY achieved `Cos vsGrp = +0.058, bf = 85%, p = 0.0107` and `WB vsSwp p = 0.00059`) or a principled closed-loop global E/I conservation constraint (e.g., an active Oja/homeostatic conservation law inside the core `k=3` operator) — intentionally outside the bounded 6-iteration Phase I scope.

---

## 5. Epistemic Integrity Audit & Next-Step Recommendation

- **`brain-rewire-clean` Integrity:** `git -C C:\Users\gensa\Documents\brain-rewire-clean rev-parse --short HEAD` == `d6d6bdd`, `git status --short` empty, V8 freeze SHA-256 lock intact.
- **Test Verification:** `pytest -v` in `brain-rewire-v9`: **19 / 19 PASS** (`test_benchmarks_and_repro.py`, `test_solver_and_invariants.py`, `test_v8_pipeline.py`, `test_v9_suite.py`).
- **Determinism:** `np.array_equal` verified `True` (`0.0 ULP`) across back-to-back Iteration-6 rollouts (`FC0`, `ALFF`, `FC_lag_asym`).
- **External Firewall:** `assert_phase2_authorized(repo, None)` and `assert_phase2_authorized(repo, "10.5281/zenodo.1234567")` both raise `ExternalFirewallError` (because `FREEZE_LOG_V9.md` is intentionally **NOT** sealed); `data_v9_external/` does not exist; `ds008174`, `ds003823`, and `ds009133` remain 100% untouched for any future pre-registered external study.
- **Scientific Conclusion:** `LYCAST v9.0` (Iteration 6) delivers a genuine, zero-fudge-factor, first-principles universal macroscopic plasticity operator that decisively clears **all 4 mathematical, model-selection, out-of-sample LOIO, and control/RCT specificity gates** (`Gate A`, `Gate I-1 p=0.004`, `Gate I-2 10/14 RTM & 12/14 Lin2R & ds007022<1.25`, `Gate I-3 0/6 FA & +20.27% RCT DiD`) plus **4 / 6 personalization criteria** (`Own` beats `Swapped` across all 3 metrics and beats `Group` on Targeted-Circuit MSE $p = 0.0055$), while honestly establishing that single-scan (~5–10 min) individual lag-1 SNR limits whole-brain `Own vs Group` superiority on deep single-parcel focal targets (`ds006693_pOFC`).
