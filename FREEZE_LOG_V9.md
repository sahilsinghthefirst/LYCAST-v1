# FREEZE LOG — Brain Rewire V9 (`LYCAST v9.0`)

- **Frozen UTC:** `2026-12-01T13:42:17.547078+00:00`
- **Git Commit (`HEAD`):** `5618742e9d7f0c904282a10c2587b4a1eaff4571`
- **Branch:** `v9-universal`
- **Tag:** `v9.0-prereg-freeze`
- **Phase II Firewall Status:** SEALED (requires `--confirm-public-prereg-doi <DOI>` matching Zenodo/OSF regex + 100% SHA-256 match to this file)
- **Test Suite Verification:** `23 / 23 PASS (pytest -v)`
- **0.0 ULP Determinism Checksum:** `0.0 ULP exact (ds002766_cast FC0+ALFF+LagAsym SHA-256: c59ebae07ab78b910341d7118f9168a7ab1306d7d3f9725a313a9be3ef50fede)`

## Cryptographic SHA-256 Digests (13 Locked Core Modules & Parameter Lock)

| File | SHA-256 Digest |
| :--- | :--- |
| `src/brain_rewire_v9/__init__.py` | `c79975820b072c2fb6dd336f059b4bf169105b5f73e47da3f655d0789c22ad7e` |
| `src/brain_rewire_v9/guards.py` | `e2be9cf05c5eb1e81deb0fb8de08343c83df41a9142c417565cb65408a5dcd96` |
| `src/brain_rewire_v9/lyapunov.py` | `6e51ef49eab13f955612b0e31b14af1608f464484b97b6b357a69fab7f678586` |
| `src/brain_rewire_v9/operator.py` | `c9a8bd3f355c41fadb5d55f084dc036a4b81bb139289977d20c2bdd538bf5daf` |
| `src/brain_rewire_v9/baselines.py` | `8fd69d19df89df44b457ccbed74534853ab84e9a16d07e37df5c3e02e69be2d6` |
| `src/brain_rewire_v9/eeg_adapter.py` | `b216837536fd49a39f88efd45b915febf69a04b71a03666f53ac630a85aebc25` |
| `src/brain_rewire_v9/cohorts.py` | `07e4ef7e1fb347c0d3563557e4fda0002734c919c2a7cef4cb8d808b49b3b894` |
| `src/brain_rewire_v9/inversion.py` | `77aa2327334530c05117d8911c1f59ff91c209ba67fd965db7eb563b7e58031c` |
| `src/brain_rewire_v9/experiments/__init__.py` | `7811d987efaba7d9cc8bc4c83a1664eb62e5302eda16ed560fd065a48de982f0` |
| `src/brain_rewire_v9/experiments/gate_a.py` | `2ff2e4628d10a0df3c83d9d5ab1bf20cd5dd8255e35063d1ba774e107c868382` |
| `src/brain_rewire_v9/experiments/phase1_loop.py` | `946d930b31c73c925782ee9e00c1dab41194c2c9a9ef230a3c850091174c341c` |
| `src/brain_rewire_v9/experiments/phase2_external.py` | `f7f47209b7b3ab08d4a9e655c0b8929f785488bad7fe6eaddf916a95c8639334` |
| `results/v9_freeze/v9_locked_params.json` | `33e42fed337e9fac9df21de509e0878bcf04611432643ab2cd00385ab3c761ad` |

## Phase I Gate Summary (Disclosed Pre-Freeze)

```json
{
  "gate_a": true,
  "gate_i1": true,
  "gate_i2": true,
  "gate_i3": true,
  "gate_i4": false
}
```

## Locked V9 Parameters & Config Summary

```json
{
  "version": "LYCAST v9.0",
  "source_iteration": 6,
  "source_report": "results/v9_dev/iter6_report.json",
  "zero_refit_locked": true,
  "op_config": {
    "tau_z_days": 0.041666666666666664,
    "tau_c_days": 7.0,
    "tau_g_days": 0.125,
    "tau_theta_days": 56.0,
    "coupling_mode": "hybrid",
    "hybrid_additive_weight": 0.45,
    "noise_invariant_sw": true,
    "bcm_mode": "log_weber",
    "delta_bound": 0.8,
    "capture_bound_cb": 0.18,
    "capture_eps": 0.0001,
    "lam_rec": 1.0,
    "g_min": 0.2,
    "g_max": 4.5,
    "hurwitz_margin": 0.05,
    "u_ext_min": 0.05,
    "gate_bcm_by_drive": false,
    "active_substeps": 2,
    "rest_geom_ratios": [
      0.025,
      0.05,
      0.1,
      0.225,
      0.6
    ],
    "continuous_first_step_days": 0.04,
    "continuous_growth_ratio": 1.25,
    "continuous_max_substep_days": 1.0,
    "max_exact_cycles": 7,
    "max_days_per_macro": 10.0
  },
  "atlas_config": {
    "kappa_0": 0.5,
    "structural_floor_eps": 0.05,
    "c_norm": 0.0,
    "rtm_target": "loo_cohort",
    "eb_shrinkage_power": 1.0,
    "spectral_parity": true,
    "focal_resolvent_damping": 0.0,
    "use_ds005598_task_map": false
  },
  "rtm_calibration": {
    "active_rtm_target": "loo_cohort",
    "gamma_rtm_used": 2.340587,
    "n_control_pairs": 122,
    "control_rtm_mse_pct_gain": 33.597
  },
  "locked_models": {
    "M0_RTM": {
      "k": 0,
      "params": {
        "eta": 0.0,
        "alpha": 0.0,
        "beta": 0.0,
        "gamma": 0.0,
        "rho": 0.5
      },
      "chi2": 1115.8381,
      "ebic": 1115.8381,
      "delta_chi2_vs_rtm": 0.0,
      "delta_ebic_vs_rtm": 0.0
    },
    "M1_Gain_Only": {
      "k": 1,
      "params": {
        "eta": 0.0,
        "alpha": 0.0,
        "beta": 0.0,
        "gamma": 0.0,
        "rho": 0.5
      },
      "chi2": 1115.8381,
      "ebic": 1123.596,
      "delta_chi2_vs_rtm": 0.0,
      "delta_ebic_vs_rtm": -7.7579
    },
    "M2_Fast_Tag": {
      "k": 2,
      "params": {
        "eta": 1.55,
        "alpha": 0.0,
        "beta": 0.0,
        "gamma": 2.9,
        "rho": 0.5
      },
      "chi2": 1071.5178,
      "ebic": 1086.1173,
      "delta_chi2_vs_rtm": 44.3203,
      "delta_ebic_vs_rtm": 29.7208
    },
    "M3_STC_Core": {
      "k": 3,
      "params": {
        "eta": 1.55,
        "alpha": 12.0,
        "beta": 0.0,
        "gamma": 4.0,
        "rho": 0.5
      },
      "chi2": 1052.5583,
      "ebic": 1073.3063,
      "delta_chi2_vs_rtm": 63.2798,
      "delta_ebic_vs_rtm": 42.5318
    },
    "M_Lin2R": {
      "k": 3,
      "params": {
        "eta": 2.2010943911742333,
        "alpha": 0.6337142947164065,
        "beta": 0.0,
        "gamma": 2.0202840124813006,
        "rho": 0.5
      },
      "chi2": 1074.3302,
      "ebic": 1095.0782,
      "delta_chi2_vs_rtm": 41.5079,
      "delta_ebic_vs_rtm": 20.7599
    }
  }
}
```
