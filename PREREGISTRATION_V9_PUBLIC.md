# Public Pre-Registration Protocol: Zero-Refit External Falsification of `LYCAST v9.0`

**Project:** Brain Rewire V9 (`LYCAST v9.0` — Continuous-Time Two-Stage Synaptic Tagging & Capture Macroscopic Brain Plasticity Operator)  
**Freeze Tag:** `v9.0-prereg-freeze` (`branch: v9-universal`)  
**Locked Code Commit (`HEAD`):** `5618742e9d7f0c904282a10c2587b4a1eaff4571`  
**Cryptographic Checksum Manifest:** `FREEZE_LOG_V9.md`  
**External Data Status at Registration:** **100% UNTOUCHED & FIREWALLED** (`ds008174`, `ds003823`, and `ds009133` have never been downloaded, inspected, or queried; programmatic execution requires a valid public Zenodo/OSF DOI plus 100% byte-for-byte SHA-256 verification against `FREEZE_LOG_V9.md`).

---

## 1. Scientific Objective & Pre-Registration Charter

This pre-registration locks **every equation, hyperparameter, structural prior, orthogonal regression-to-the-mean (RTM) calibration constant, normative reference, and fitted plasticity parameter** of `LYCAST v9.0` (Iteration 6) **prior to** downloading or inspecting three completely unseen external human neuroimaging randomized controlled trials (RCTs):

1. **`ds008174`** (`doi:10.18112/openneuro.ds008174.v1.0.0`): Clinical double-blind active vs. sham continuous theta-burst stimulation (cTBS) RCT in cervical dystonia (resting-state fMRI).
2. **`ds003823`** (`doi:10.18112/openneuro.ds003823.v1.3.5`): Large-sample (`n = 177`) 5-week daily heart-rate variability (HRV) biofeedback vs. active control multi-echo resting-state fMRI RCT.
3. **`ds009133`** (`doi:10.18112/openneuro.ds009133.v2.0.0`): Cross-modal double-blind Active (`2.0 mA`) / Minimal (`0.3 mA`) / Sham (`0.0 mA`) transcranial direct current stimulation (tDCS) resting EEG + TMS-EEG dose-response RCT (`n = 42`).

### Zero-Refit & Epistemic Integrity Commitment
- **Zero refitting:** No model parameter $(\eta, \alpha, \beta, \gamma, \rho)$, universal drive scale ($\kappa_0 = 0.50$), capture ceiling ($C_b = 0.18$), coupling weight ($w_a = 0.45$), or control-only RTM constant ($\gamma_{\text{RTM}} = 2.340587$) may be adjusted after this registration is timestamped.
- **Zero cohort-specific tuning:** Every external cohort receives the exact same universal drive constant $\kappa_0 = 0.50$ (with polarity $\pm 1$ determined strictly by published intervention physics, and zero-free-parameter linear current scaling on `ds009133`).
- **One-shot binary evaluation & explicit No V10 commitment:** Phase II executes once via `python -m brain_rewire_v9.experiments.phase2_external --confirm-public-prereg-doi <DOI>`, producing an immutable binary outcome (**Outcome A** vs. **Outcome B**, Section 6). Regardless of outcome, **no Version 10 (`V10`) architecture iteration will be launched on these datasets**.

---

## 2. Frozen `LYCAST v9.0` Mathematical Specification

### 2.1 Continuous-Time Pre-Intervention Baseline Twin (`Cayley–Smith MOU`)
Each pre-intervention recording (fMRI at sampling interval $\Delta t = \text{TR} \in [0.555, 3.0]\text{ s}$, or alpha-band Hilbert log-amplitude EEG envelope at native $\Delta t = 10\text{ ms}$) is mapped strictly from pre-intervention data into a continuous-time Multivariate Ornstein–Uhlenbeck (MOU) generator $(J_0, \Sigma_{\text{in},0})$:
$$
\mathrm{d}x(t) = J_0\,x(t)\,\mathrm{d}t + L_0\,\mathrm{d}W(t), \qquad J_0 = -\operatorname{diag}(d_0) + W_0, \qquad \Sigma_{\text{in},0} = L_0 L_0^\top \succ 0,
$$
where stationary covariance satisfies the continuous Lyapunov equation solved exclusively via exact Patch-1 Cayley–Smith doubling (zero eigendecomposition backprop):
$$
J_0 \Sigma_0 + \Sigma_0 J_0^\top + \Sigma_{\text{in},0} = 0.
$$
Per-subject Empirical-Bayes (EB) twins shrink noisy single-scan estimates $(\hat{\Sigma}_{0,s}, \hat{M}_s)$ toward the pre-intervention cohort prior $(\bar{\Sigma}_0, \bar{M})$ using strictly pre-scan split-half Spearman–Brown reliability $\rho_s \in [0.05, 0.98]$:
$$
\Sigma_{\text{EB},s} = \rho_s \hat{\Sigma}_{0,s} + (1 - \rho_s)\bar{\Sigma}_0, \qquad M_{\text{EB},s} = \rho_s \hat{M}_s + (1 - \rho_s)\bar{M},
$$
with Girko circular-law pre-intervention spectral-abscissa parity (`spectral_parity = True`) ensuring individual twins match the cohort-prior stability margin $\max\operatorname{Re}\lambda(J_{0,s}) \le -\max(0.08, -\max\operatorname{Re}\lambda(\bar{J}_0))$.

### 2.2 Hybrid Structurally Gated Plasticity Readout
Given synaptic fast tag $z_{ij}(t)$, consolidated synaptic capture $c_{ij}(t)$, and nodal homeostatic log-gain $\ell_i(t)$, define the smooth bounded synaptic state $\Delta_{\text{eff}} = \delta_{\max}\tanh\!\big((z + c)/\delta_{\max}\big)$ ($\delta_{\max} = 0.80$, zero diagonal) and bounded nodal gain $g_i(\ell_i) = \exp\!\big(s_\pm\tanh(\ell_i / s_\pm)\big) \in (0.20, 4.50)$ with exact unit slope at $\ell_i = 0$. Using the normalized MICA-MICs structural gate $\tilde{C} \in [0, 1]^{N\times N}$ (floor $\varepsilon_{\text{struct}} = 0.05$) and noise-invariant continuous-time coupling scale $s_W = \overline{d}_0 / (3\sqrt{N})$, the effective matrices at time $t$ are:
$$
W_t = w_a\big(W_0 + s_W(\tilde{C} \odot \Delta_{\text{eff}})\big) + (1 - w_a)\big(W_0 \odot R_m\big), \qquad
L_t = w_a\big(L_0 + s_L(\tilde{C} \odot \Delta_{\text{eff}})\big) + (1 - w_a)\big(\operatorname{diag}(L_0) + L_{0,\text{off}} \odot R_m\big),
$$
with locked $w_a = 0.45$, $R_m = \max(1 + \Delta_{\text{eff}}, 0.02)$, $J_t = -\operatorname{diag}(d_0) + \operatorname{diag}(g_t)W_t$, and $\Sigma_{\text{in},t} = B_t B_t^\top$ where $B_t = \operatorname{diag}(g_t \odot u_{\text{ext}}(t))L_t$. Normalized instantaneous nodal activity is:
$$
a_i(t) = \sqrt{\frac{[\Sigma(t)]_{ii}}{\theta_{\text{ref},i}}}, \qquad \text{with exact fixed point } a_i \equiv 1 \text{ at } (z, c, \ell, u_{\text{ext}}) = (0, 0, 0, \mathbf{1}).
$$

### 2.3 Four-Timescale Closed-Loop Plasticity Dynamics (`M3_STC_Core`)
With biologically fixed timescales $\tau_z = 1\text{ h}$ ($1/24\text{ d}$), $\tau_c = 7\text{ d}$, $\tau_g = 3\text{ h}$ ($0.125\text{ d}$), and $\tau_\theta = 56\text{ d}$:
1. **Weber–Fechner Log-Ratio BCM Fast Synaptic Tagging (`log_weber`):**
   $$
   \phi_i = \tanh\!\left(2\ln\frac{a_i}{\theta_{M,i}}\right), \qquad \Phi_{ij} = (1 - \rho)\phi_i a_j + \rho a_i \phi_j \quad (\rho = 0.5, \; \Phi_{ii} = 0),
   $$
   $$
   \tau_z \frac{\mathrm{d}z}{\mathrm{d}t} = -z + \eta\,\Phi.
   $$
2. **Smooth $C^\infty$ Protein-Limited Soft-Bounded Synaptic Capture ($|c_{ij}(t)| < C_b$ for all $t \ge 0$):**
   $$
   \tau_c \frac{\mathrm{d}c}{\mathrm{d}t} = \alpha\,z - \left(\lambda_{\text{rec}} + \frac{\alpha\,s_\varepsilon(z)}{C_b}\right)c, \qquad s_\varepsilon(z) = \sqrt{z^2 + \varepsilon^2} - \varepsilon,
   $$
   with locked $C_b = 0.18$, $\lambda_{\text{rec}} = 1.0$, $\varepsilon = 10^{-4}$ (and $\beta = 0$ in `M3_STC_Core`).
3. **Homeostatic Nodal Gain & Sliding BCM Metaplastic Threshold:**
   $$
   \tau_g \frac{\mathrm{d}\ell}{\mathrm{d}t} = -\ell - \gamma\,(a - \mathbf{1}), \qquad \tau_\theta \frac{\mathrm{d}\theta_M}{\mathrm{d}t} = -\theta_M + a^{\odot 2}.
   $$
4. **Universal Intervention Drive Mapping ($\kappa_0 = 0.50$):**
   - Focal neuromodulation (rTMS, cTBS, tDCS): $u_{\text{ext}} = \max\!\big(\exp(\kappa_{\text{eff}}\,\Delta x / \|\Delta x\|_\infty), 0.05\big)$ with linear response $\Delta x = (-J_0)^{-1}b_{\text{stim}}$.
   - Behavioral / biofeedback interventions: $u_{\text{ext}} = \max\!\big(\mathbf{1} + \kappa_0\,b_{\text{stim}}/\|b_{\text{stim}}\|_\infty, 0.05\big)$.

### 2.4 Orthogonal Baselines (`M0_RTM` & Equal-Complexity `M_Lin2R`)
- **`M0_RTM` ($k = 0$):** Pre-registered orthogonal regression-to-the-mean null calibrated **strictly on the 6 internal control/sham arms** ($n = 122$ pairs; zero active data):
  $$
  \widehat{\Delta \text{FC}}_{0,\text{RTM}}^{(s)} = -\min\!\big(\gamma_{\text{RTM}}(1 - \rho_s), 0.95\big)\,\big(\text{FC}_{0,\text{pre}}^{(s)} - \text{FC}_{0,\text{ref}}^{(s)}\big), \qquad \gamma_{\text{RTM}} = 2.340587,
  $$
  where $\text{FC}_{0,\text{ref}}^{(s)}$ is the leave-one-out pre-intervention cohort mean (`rtm_target = "loo_cohort"`).
- **`M_Lin2R` ($k = 3$):** Equal-complexity open-loop linear two-rate state-space comparator sharing identical timescales $(\tau_z, \tau_c, \tau_g)$ and readout operator without nonlinear BCM threshold $\theta_M$, soft-bounded capture $C_b$, or closed-loop activity feedback.

### 2.5 Exact Locked Constants (`results/v9_freeze/v9_locked_params.json`)

| Component | Locked Values |
| :--- | :--- |
| **`M3_STC_Core` ($k=3$)** | $\eta = 1.55$, $\alpha = 12.00$, $\beta = 0.00$, $\gamma = 4.00$, $\rho = 0.50$ |
| **`M_Lin2R` ($k=3$)** | $\eta = 2.201094$, $\alpha = 0.633714$, $\beta = 0.00$, $\gamma = 2.020284$, $\rho = 0.50$ |
| **Universal Drive & RTM** | $\kappa_0 = 0.50$, $\gamma_{\text{RTM}} = 2.340587$ (`loo_cohort`), $c_{\text{norm}} = 0.0$ |
| **Operator Hyperparameters** | `coupling_mode="hybrid"` ($w_a = 0.45$), `bcm_mode="log_weber"`, `noise_invariant_sw=True`, `spectral_parity=True`, $C_b = 0.18$, $\delta_{\max} = 0.80$, `max_days_per_macro=10.0`, `focal_resolvent_damping=0.0` |
| **Healthy Normative Reference** | Locked from $n = 274$ unique healthy pre-intervention internal subjects (zero clinical / post-scan access) |

---

## 3. Read-Only Parameter-Bound Profile Diagnostic (`bound_profile_diagnostic.json`)

Because Iteration 6's locked $\alpha = 12.0$ and $\gamma = 4.00$ lie on their Phase I optimizer upper bounds ($[0, 12]$ and $[0, 4]$), a strictly read-only 1D exact-ODE profile sweep was executed on the 14-arm internal objective ($n_{\text{eff}} = 468$, $v_{\text{proj}} = 979.5826$, exact reproduction of locked Iter 6 $\chi^2 = 1052.5583$, $\Delta\chi^2 = +63.2798$, $\Delta\text{EBIC} = +42.5318$) **without modifying any locked parameter**:

### 3.1 Capture-Rate Profile ($\alpha \in \{6, 9, 12, 16, 24\}$, fixed $\eta = 1.55, \gamma = 4.00$)

| $\alpha$ | Exact $\Delta\chi^2$ vs `M0_RTM` | Exact Chen–Chen $\Delta\text{EBIC}$ | Global $\max|c_{ij}|$ ($< C_b = 0.18$) | `ds007022` Ratio (Tgt / WB) |
| :---: | :---: | :---: | :---: | :---: |
| `6.0` | `+57.67` | `+36.92` | `0.16569` (`ds002766_cast`) | `0.9528 / 0.9509` |
| `9.0` | `+65.48` | `+44.74` | `0.17052` (`ds002766_cast`) | `0.9503 / 0.9343` |
| **`12.0` (Locked)** | **`+63.28`** | **`+42.53`** | **`0.17296`** (`ds002766_cast`) | **`0.9739 / 0.9767`** |
| `16.0` | `+55.39` | `+34.64` | `0.17473` (`ds002766_cast`) | `0.9672 / 0.9976` |
| `24.0` | `+70.12` | `+49.37` | `0.17651` (`ds002766_cast`) | `0.9748 / 0.9518` |

### 3.2 Homeostatic-Gain Profile ($\gamma \in \{2, 3, 4, 5, 6\}$, fixed $\eta = 1.55, \alpha = 12.0$)

| $\gamma$ | Exact $\Delta\chi^2$ vs `M0_RTM` | Exact Chen–Chen $\Delta\text{EBIC}$ | Global $\max|c_{ij}|$ | `ds007022` Ratio (Tgt / WB) |
| :---: | :---: | :---: | :---: | :---: |
| `2.0` | `-13.45` | `-34.20` | `0.17530` | `2.9667 / 2.1943` (under-damped) |
| `3.0` | `+60.82` | `+40.07` | `0.17420` | `1.0108 / 0.9667` |
| **`4.0` (Locked)** | **`+63.28`** | **`+42.53`** | **`0.17296`** | **`0.9739 / 0.9767`** |
| `5.0` | `+66.13` | `+45.38` | `0.17157` | `0.9428 / 0.9231` |
| `6.0` | `+55.92` | `+35.17` | `0.17026` | `0.9698 / 0.9475` |

### 3.3 Physical Interpretation of Boundaries
- **$\alpha = 12.0$ sits on a broad, protein-limited saturation plateau:** Across a $4\times$ span ($\alpha \in [6, 24]$), $\max|c_{ij}|$ asymptotes smoothly inside $[0.1657, 0.1765] < C_b = 0.1800$, `ds007022` remains strictly bounded ($< 1.00$), and $\Delta\text{EBIC}$ stays strongly positive ($+34.6$ to $+49.4$, with mild projective-step ripple rather than runaway divergence).
- **$\gamma = 4.00$ sits near the interior optimum of a flat homeostatic ridge:** There is a sharp **lower** physical stability threshold below $\gamma \approx 2.5$ (where multi-week homeostatic feedback cannot prevent 26-week drift on `ds007022`, ratio $2.97$), transitioning into a broad, stable plateau for $\gamma \in [3.0, 6.0]$ that peaks gently around $\gamma \approx 4.0\text{–}5.0$ and turns downward at $\gamma = 6.0$ (`+35.17`). Neither locked boundary reflects an unstable cliff.

---

## 4. Transparent Pre-Freeze Phase I Record (`4 / 5` Exit Gates PASS)

Phase I executed strictly within its bounded 6-iteration budget across 14 internal active arms, 6 internal control/sham arms ($n = 122$), 4 internal RCT Active-vs-Sham pairs, and 1 acute 3 h sleep-restriction boundary cohort (`ds000201`). **All results below are disclosed verbatim prior to Phase II:**

| Exit Gate | Criterion | Iteration 6 Verified Result | Status |
| :--- | :--- | :--- | :---: |
| **Gate A (`A1–A3`)** | Exact fixed point, null invariance, Patch-1 VJP $\le 10^{-7}$, 182 d projective $\le 10^{-3}$, 365 d $|c|<C_b$, 0/6 null FA, 8/8 blind fMRI+EEG recovery | `fp=2.22e-16`, `null=0.0`, `vjp=6.36e-9`, `proj182=1.96e-5`, `365d_c=0.1791<0.18`, `0/6 FA`, `8/8 blind` (`fMRI MAE=0.0040`, `EEG 10ms MAE=0.0252`) | **PASS** |
| **Gate I-1** | `M3_STC_Core` beats `M0_RTM`, `M2_Fast_Tag`, and `M_Lin2R` on exact Chen–Chen EBIC with `N_perm=250` cluster $p < 0.01$ on BOTH 14-arm & Leave-`ds002766`-Out | **14-arm (`252` clusters):** `M3-RTM=+42.53 (p=0.004)`, `M3-M2=+12.81 (p=0.008)`, `M3-Lin2R=+21.77 (p=0.004)`<br>**Leave-Cast (`249` clusters):** `M3-RTM=+39.07 (p=0.004)`, `M3-M2=+10.50 (p=0.004)`, `M3-Lin2R=+19.91 (p=0.004)` | **PASS** |
| **Gate I-2** | 14-fold LOIO: `ds007022` ratio $< 1.25$; targeted MSE beats BOTH `M0_RTM` & `M_Lin2R` on $\ge 10/14$ folds with positive median % gain | `ds007022` ratio `1.168 / 1.061 < 1.25`; beats `M0_RTM` **`10/14`** (`med = +5.20%`); beats `M_Lin2R` **`12/14`** (`med = +3.10%`) | **PASS** |
| **Gate I-3** | `0/6` control/sham synaptic FA; positive pooled internal RCT Active-minus-Sham DiD targeted cosine & MSE gain | **`0/6` Control/Sham FA**; Pooled RCT DiD **`cos = +0.5091`**, Targeted MSE gain **`+20.27%`** (`3/4` RCTs $> 0$: `ds003037 +29.74%`, `ds006693_aOFC +25.68%`, `ds006693_pOFC +4.38%`, `ds001408 -0.64%`); 3 h sleep (`ds000201`) honest negative boundary (`cos = -0.449`) | **PASS** |
| **Gate I-4** | Pooled multi-subject active arms ($n = 331$): `Own EB-Twin` beats BOTH `Swapped` & `Group` on 6 metrics (`WB MSE`, `Tgt MSE`, `WB Cos` $\times$ `{vsSwp, vsGrp}`, Wilcoxon $p < 0.05$) | **4 / 6 PASS:** `WB vsSwp` (`64.3%, p < 1e-5`), `Tgt vsSwp` (`62.8%, p < 1e-5`), **`Tgt vsGrp` (`56.2%, p = 0.00549`)**, `Cos vsSwp` (`56.5%, p = 0.01327`)<br>**2 / 6 FAIL:** `WB vsGrp` (`52.9%, p = 0.2102`), `Cos vsGrp` (`53.2%, p = 0.5773`) | **DISCLOSED FAIL (4/6)** |

### Explicit Disclosure of the Gate I-4 Single-Scan SNR Boundary
Phase I established that on short single-echo resting fMRI scans (~5–10 min), off-diagonal lag-1 transition reliability ($\bar{\rho}_{M,\text{off}} \approx 0.31$) is $\sim 2.5\times$ lower than zero-lag FC reliability ($\bar{\rho}_\Sigma \approx 0.77$). While `9 / 13` internal active arms already beat the Group-Average Twin on whole-brain cosine (and high-SNR multi-session `ds007022` achieves `bf = 85%, p = 0.0107`), a single deep ventral 1-parcel cTBS arm (`ds006693_pOFC_cTBS`, $n = 23$) experienced DC-resolvent global-mode sign flips under $(-J_0)^{-1}b$, pulling pooled whole-brain `Own vs Group` below significance. **We intentionally do NOT add an ad-hoc Iteration 7 modification on internal data**; instead, we pre-register Targeted-Circuit & Swapped personalization as our primary Phase II individualization endpoint and designate whole-brain `Own vs Group` on high-SNR multi-echo `ds003823` ($n = 177$) as a direct secondary observability test.

---

## 5. Pre-Registered Phase II External Cohorts & Deterministic Pipeline

All three external cohorts will be processed in a single zero-refit pass by `src/brain_rewire_v9/experiments/phase2_external.py`:

| Cohort & DOI | Modality & Protocol | Pre-Registered Circuit / Scaling (Zero Tuning) | Deterministic Loader | Primary Endpoints |
| :--- | :--- | :--- | :--- | :--- |
| **`ds008174`**<br>`10.18112/openneuro.ds008174.v1.0.0` | Resting fMRI; double-blind active vs. sham cTBS in cervical dystonia; `polarity = -1`, `kappa_0 = 0.50`, 14 d pulsed (`1 min/d`), focal linear response | 12 Schaefer-200 bilateral dorsal SomMot/premotor parcels (`MNI (±32, -18, 60)`, radius 20 mm: indices `[22, 23, 25, 27, 29, 40, 126, 128, 129, 130, 133, 144]`, or explicit BIDS coil MNI if provided); normative clinical setpoint `theta_{M,0,s}` (`c_norm = 0.0`, exact zero sham drift) | fMRIPrep MNI152 derivative loader or native N4-lite + 12-DOF affine / 6-DOF rigid alignment, detrend, `0.01–0.10 Hz` Butterworth, DVARS MAD `z > 3.5` scrub | `0` sham FA; positive Active-minus-Sham DiD (Tgt MSE gain & cosine); `M3` beats `M0_RTM` & `M_Lin2R` on targeted MSE |
| **`ds003823`**<br>`10.18112/openneuro.ds003823.v1.3.5` | Multi-echo resting fMRI (`n = 177`); 5-week daily HRV biofeedback vs. control RCT; `polarity = +1`, `kappa_0 = 0.50`, 35 d pulsed (`30 min/d`), direct behavioral drive | 26 Schaefer-200 autonomic/interoceptive regulatory parcels (`SalVentAttn_FrOperIns` + `SalVentAttn_Med` + bilateral `Default` medial PFC `|x| <= 16, y >= 25`: indices `[46, 47, 48, 49, 51, 52, 53, 83, 85, 87, 88, 89, 90, 91, 151, 152, 153, 154, 155, 156, 157, 190, 191, 192, 193, 194]`) | Posse (1999) voxelwise log-linear $T_2^*$-optimal multi-echo combination (`T2* in [10, 120] ms`) or fMRIPrep MNI152 optcom derivative | `0` control FA; positive Active-vs-Control DiD; `M3` beats `M0_RTM` & `M_Lin2R`; **Primary Personalization** (`Own > Swapped` WB & Tgt MSE + `Own > Group` Tgt MSE, Wilcoxon $p < 0.05$); **Secondary** (`Own > Group` WB MSE & Cos) |
| **`ds009133`**<br>`10.18112/openneuro.ds009133.v2.0.0` | Resting EEG + TMS-EEG (`n = 42`); double-blind Active (`2.0 mA`) / Minimal (`0.3 mA`) / Sham (`0.0 mA`) tDCS; `polarity = +1`, 20 min on + 10 min rest, focal linear response | Zero-free-parameter linear current scaling: `2.0 mA -> kappa_eff = 0.500`, `0.3 mA -> 0.075`, `0.0 mA -> 0.000`; prefrontal/anode montage channels (`F3/F4/FP/AF/FC`) | Deterministic MNE BIDS auto-loader (`.set`, `.vhdr`, `.edf`, `.bdf`) -> `8–13 Hz` Butterworth + Hilbert log-amplitude envelope at `100 Hz` (`dt = 10 ms`) -> continuous-time Cayley–Smith MOU adapter | `0` sham FA; positive Active (`2.0 mA`) vs. Sham (`0.0 mA`) DiD; `M3` beats `M0_RTM` & `M_Lin2R`; **Monotonic Dose Ordering** (`2.0 mA > 0.3 mA > 0.0 mA` along frozen `M3` targeted direction) |

---

## 6. Immutable Binary Decision Criteria (No V10 Commitment)

The Phase II runner (`compute_phase2_verdict` in `phase2_external.py`) evaluates the following locked binary rules automatically and emits `results/v9_external/PHASE2_EXTERNAL_VERDICT.json`:

### **Outcome A — `OUTCOME_A_UNIVERSAL_LAW_CONFIRMED`**
Requires **ALL FOUR** primary external criteria simultaneously with zero refitting:
1. **Zero External False Alarms:** `0 / 3` sham/control arms trigger synaptic Chen–Chen EBIC false alarms (`ds008174` sham, `ds003823` control, `ds009133` sham).
2. **Causal RCT Specificity Across External Cohorts:** Positive Active-minus-Sham/Control DiD (both `did_tgt_pct_gain > 0` AND `cos_tgt_did > 0`) on at least **`2 / 3`** external RCTs.
3. **Mechanistic Dominance Over Both Orthogonal Baselines:** Frozen `M3_STC_Core` outperforms **both** `M0_RTM` and equal-complexity `M_Lin2R` on targeted-circuit MSE on at least **`2 / 3`** external active arms.
4. **Large-`n` Individualization Confirmation (`ds003823`):** On the `n = 177` multi-echo active arm, paired `Own EB-Twin` significantly beats `Swapped EB-Twins` on both Whole-Brain and Targeted-Circuit MSE AND significantly beats `Group-Average Twin` on Targeted-Circuit MSE (Wilcoxon $p < 0.05$).

*(Pre-registered secondary diagnostics reported alongside the binary verdict: whole-brain `Own vs Group` MSE and Cosine on multi-echo `ds003823`, and strict monotonic `2.0 mA > 0.3 mA > 0.0 mA` projected dose ordering on `ds009133` EEG.)*

### **Outcome B — `OUTCOME_B_OBSERVABILITY_LIMIT_OR_FALSIFIED`**
Triggered automatically if **any** of the four primary Outcome A criteria fail. Under Outcome B, we report the exact domain of failure (clinical baseline shift, multi-echo personalization, or cross-modal EEG generalization) verbatim as a rigorous scientific falsification / observability bound. **In both Outcome A and Outcome B, no V10 parameter refitting or post-hoc architectural iteration will be performed on these datasets.**

---

## 7. Reproducibility & Execution Command

- **Pre-Freeze Verification:** `pytest -v` (`23 / 23 PASS`, including synthetic BIDS dry-run across single-echo fMRI, 3-echo $T_2^*$-optimal fMRI, BrainVision/MNE EEG, Gate A `0.0000` PSD clip, and SHA-256 tamper rejection) and back-to-back `0.0 ULP` float64 determinism under single-threaded CPU BLAS (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`).
- **Authorized One-Shot Execution Command (only after public Zenodo/OSF DOI minting):**
  ```bash
  python -m brain_rewire_v9.experiments.phase2_external --confirm-public-prereg-doi <PUBLIC_ZENODO_OR_OSF_DOI>
  ```
