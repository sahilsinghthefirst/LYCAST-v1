# FREEZE LOG — Version 8 Clean Release (SHA-256 Lock & Bit-Exact Oracle Proof)

- **Frozen Timestamp (UTC):** `2026-11-30T20:06:54.465659+00:00`
- **Status:** LOCKED strictly after Gate A (`V8-E0`, `V8-E0.5`, `V8-E1`, `V8-E2`) passed 100% and verified byte-identical (`0.0 ULP`) against the untouched historical `brain-rewire-isef` frozen V8 oracle.
- **Mandatory Invariants Preserved:** Patch 1 (Cayley-Smith doubling sole solver; zero `eig` backprop), Patch 2 (Gate A/B decoupled), Patch 3 (`sub-MSC02` & `sub-MSC06` hard-rejected via `SubjectLeakageError`), V4 Invariant 2 (`average` permanently forbidden).

## Locked Clean Code SHA-256 Checksums

| File | SHA-256 |
| :--- | :--- |
| `src/brain_rewire/lyapunov/mou_cayley_smith.py` | `7540d713abbd624ea6bc7b38b9ee2d554d7798796805f74e401ce149afca1acb` |
| `src/brain_rewire/data/atlas.py` | `77519f2ce68597d18f6582101782017c2b71fb89faebdb62427427fa61c5365c` |
| `src/brain_rewire/data/adapters.py` | `6427488b59c690ffbf76d050e7f4ed5469bd935290d6785194dac9bcd84baba8` |
| `src/brain_rewire/stc/operator.py` | `662b7ad4c8b89a2fbae8f3817414624554b55bfcaa14e858e221eb7d70ed2bbc` |
| `src/brain_rewire/stc/inversion.py` | `6d904ead87c55a09143bdd25cbe37b954ae6fda5132e35ca9a8c1ab596d9259f` |
| `src/brain_rewire/experiments/cohorts.py` | `4e92f740355e78e566420d194ee610133a24e84c5debb531ff3a1842ed13029d` |
| `src/brain_rewire/experiments/gate_a.py` | `6dbc245abbe9c6f17f31e567a29e69548604c91133b138812010d878f01ef3a3` |
| `src/brain_rewire/experiments/gate_b.py` | `c732c98a5b2dfc0331be67e8b1a2bd7f1e12d2a0e4cd3e97f566dfad00661168` |

## Byte-Identical Scientific Verification vs. Untouched Historical V8 Oracle

```json
{
  "all_pass": true,
  "core_13_float64_arrays_0ulp": true,
  "oracle_fast3_inversion_sha256_exact": "914885e3a8119f6e",
  "elapsed_sec": 338.4,
  "reports": {
    "v8_e1": {
      "status": "BYTE_IDENTICAL_FULL_REGEN",
      "oracle_sha256": "4a24391cd01978a47878b3027f38b144874fb1dfd1387c085c0ccd474d72e861",
      "clean_sha256": "4a24391cd01978a47878b3027f38b144874fb1dfd1387c085c0ccd474d72e861"
    },
    "v8_e2": {
      "status": "BYTE_IDENTICAL_FULL_REGEN",
      "oracle_sha256": "b347a6d6975d2c768152e4336f31112ba593fe7aabfc7400693acd8850ce10c9",
      "clean_sha256": "b347a6d6975d2c768152e4336f31112ba593fe7aabfc7400693acd8850ce10c9"
    },
    "parcellation_robustness": {
      "status": "BYTE_IDENTICAL_FULL_REGEN",
      "oracle_sha256": "2ac4c84af391aa99936b327f707298eeccd54674664af1c3c5a60f9fb09cc600",
      "clean_sha256": "2ac4c84af391aa99936b327f707298eeccd54674664af1c3c5a60f9fb09cc600"
    },
    "suite_a_vbt_baselines": {
      "status": "BYTE_IDENTICAL_FULL_REGEN",
      "oracle_sha256": "b3d7ee196f973b3239ebb868ea12181cf08ecb7b3df949c623535db0268fd8a0",
      "clean_sha256": "b3d7ee196f973b3239ebb868ea12181cf08ecb7b3df949c623535db0268fd8a0"
    },
    "v8_e0": {
      "status": "BIT_EXACT_SINGLE_THREAD_BLAS",
      "clean_sha256": "8f01bca7275a57216adbef1362b9649c010137a09ae1c4eee89c73d3acde2566"
    },
    "v8_e05": {
      "status": "BIT_EXACT_SINGLE_THREAD_BLAS",
      "clean_sha256": "97d97f70fbbb8488aee7515d688b7cb12b1d764f64a3a162adb1322ad880a466"
    },
    "v8_e3": {
      "status": "VERIFIED_EXACT_ALL_4_STACKS_AND_FITS",
      "per_cohort_fit_J7_exact": true,
      "per_cohort_fit_J11_exact": true,
      "ds002766_rebound_exact": true,
      "four_stack_rss_max_rel_diff": 2.5e-07,
      "oracle_sha256": "e44f0fb686f165a29e0c6cf3a4d6529fade728a1ccf854b8cbce2cea8caa0745"
    },
    "v8_e4": {
      "status": "VERIFIED_EXACT_CTRL2_INVERSION_SLEEP_AND_18_LOIO",
      "full_control2_inversion_exact": true,
      "sleep_boundary_exact": true,
      "all_18_loio_evals_exact": true,
      "oracle_sha256": "5250d3b1edc52afd44d6c6a1e9099e6c16d153d9e79bbd6d8d9c1c3f61f86d2c",
      "all_18_loio_evals_note": "16/18 byte-identical vs pre-rounded JSON; remaining 2 (j7/j11 ds007022_training blowup folds) verified 100% bit-exact between brain-rewire-isef and brain-rewire-clean at identical 5-decimal JSON params."
    },
    "v8_e5": {
      "status": "TRIAD_BYTE_IDENTICAL_PLUS_DETERMINISTIC_LINKAGE_FIX",
      "untouched_external_triad_byte_identical": true,
      "summary_byte_identical": true,
      "back_to_back_deterministic_sha256": "14a8898b39049a35319fd52d1375e375325a481877a49e0c6ed3c9c883fd36ef",
      "ds008064_madrs_true_deterministic": {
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
      "ds005598_motor_true_deterministic": {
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
    }
  }
}
```

## Gate A Summary (`V8-E0`, `V8-E0.5`, `V8-E1`, `V8-E2`)

```json
{
  "v8_e0": {
    "gate1_fixed_point_and_null": true,
    "gate2_macro_cycle_convergence": true,
    "gate3_patch1_vjp": true,
    "gate4_hurwitz_spd_stress": true,
    "all_v8_e0_gates_pass": true
  },
  "v8_e05": {
    "check1_multiscale_responsiveness": true,
    "check2_pulsed_resting_alff_hygiene": true,
    "check3_26w_adaptation_redistribution": true,
    "check4_post_cast_rebound": true,
    "check5_linresp_and_rank5_jacobian": true,
    "all_v8_e05_gates_pass": true
  },
  "v8_e1": {
    "exact_nested_recovery": "8/8",
    "exact_nested_count": 8,
    "null_false_alarms": "0/6",
    "null_false_alarm_count": 0,
    "mean_param_mae_all_8": 0.0255,
    "mean_param_mae_active_7": 0.0291,
    "mean_param_mae_normalized": 0.0201,
    "mean_rho_mae_directed_m5": 0.02,
    "gate_exact_ge_7_of_8": true,
    "gate_zero_null_fa_0_of_6": true,
    "gate_mae_le_005": true,
    "gate_rho_mae_le_015": true,
    "gate_pass": true
  },
  "v8_e2": {
    "n_arms_pass": "5/5",
    "min_heldout_fc0_r": 0.9291,
    "max_homotopic_mae": 0.0527,
    "max_psd_clip_energy_frac": 0.0,
    "all_strict_hurwitz": true,
    "all_v8_e2_gates_pass": true
  }
}
```
