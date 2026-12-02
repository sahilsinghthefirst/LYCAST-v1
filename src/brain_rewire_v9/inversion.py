from __future__ import annotations

import math
import os
import pickle
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares, minimize
from scipy.stats import chi2 as chi2_dist

from brain_rewire_v9.operator import (
    V9_NESTED_MODELS,
    V9Baseline,
    V9OperatorConfig,
    V9Parameters,
    V9SegmentSpec,
    V9Trajectory,
    V9TwoStageSTCOperator,
)

V9_ETA_GRID = np.array([0.0, 0.35, 0.85, 1.55, 2.55, 4.0], dtype=np.float64)
V9_ALP_GRID = np.array([0.0, 0.8, 2.0, 3.6, 6.2, 12.0], dtype=np.float64)
V9_GAM_GRID = np.array([0.0, 0.35, 0.9, 1.95, 2.9, 4.0], dtype=np.float64)


def compute_chen_chen_ebic(
    chi2: float, k: int, bic_penalty_per_param: float, total_p: int = 5
) -> float:
    comb_pen = math.log(math.comb(total_p, int(k))) if 0 <= int(k) <= total_p else 0.0
    return float(chi2) + float(k) * float(bic_penalty_per_param) + comb_pen


def circuit_edge_masks(
    n_rois: int,
    triu_idx: tuple[np.ndarray, np.ndarray],
    active_nodes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    iu, ju = triu_idx
    if len(active_nodes) == 0:
        all_m = np.ones(len(iu), dtype=bool)
        return all_m, all_m
    in_i = np.isin(iu, active_nodes)
    in_j = np.isin(ju, active_nodes)
    intra = in_i & in_j
    cross = in_i ^ in_j
    tgt = in_i | in_j
    if int(np.sum(intra)) < 2:
        intra = tgt
    if int(np.sum(cross)) < 2:
        cross = tgt
    return intra, cross


def compute_unbiased_redistribution_stats(
    fc0_mean: np.ndarray,
    subject_fc0: np.ndarray | None,
    frozen_fc0: np.ndarray,
    eval_indices: list[int],
    pre_indices: list[int],
    triu_idx: tuple[np.ndarray, np.ndarray],
    intra_mask: np.ndarray,
    cross_mask: np.ndarray,
    baseline_difference: bool,
) -> dict[str, Any]:
    ev = np.asarray(eval_indices, dtype=int)
    pre = np.asarray(pre_indices, dtype=int)

    if baseline_difference and len(pre) > 0:
        dfc_mean = (fc0_mean[ev].mean(axis=0) - fc0_mean[pre].mean(axis=0))[triu_idx]
        frz_dfc = (frozen_fc0[ev].mean(axis=0) - frozen_fc0[pre].mean(axis=0))[triu_idx]
    else:
        dfc_mean = (fc0_mean[ev].mean(axis=0) - frozen_fc0[ev].mean(axis=0))[triu_idx]
        frz_dfc = np.zeros_like(dfc_mean)

    dfc_net = dfc_mean - frz_dfc
    raw_var_intra = float(np.var(dfc_net[intra_mask]))
    raw_var_cross = float(np.var(dfc_net[cross_mask]))

    if subject_fc0 is not None and subject_fc0.shape[0] >= 2:
        n_s = int(subject_fc0.shape[0])
        if baseline_difference and len(pre) > 0:
            dfc_sub = (subject_fc0[:, ev].mean(axis=1) - subject_fc0[:, pre].mean(axis=1))[:, triu_idx[0], triu_idx[1]]
        else:
            dfc_sub = (subject_fc0[:, ev].mean(axis=1) - frozen_fc0[ev].mean(axis=0)[None, :, :])[:, triu_idx[0], triu_idx[1]]
        dfc_sub_net = dfc_sub - frz_dfc[None, :]
        e_sub = dfc_sub_net - dfc_sub_net.mean(axis=0, keepdims=True)

        noise_var_intra = float(np.sum(np.var(e_sub[:, intra_mask], axis=1)) / (n_s * (n_s - 1)))
        noise_var_cross = float(np.sum(np.var(e_sub[:, cross_mask], axis=1)) / (n_s * (n_s - 1)))
        unbiased_intra = raw_var_intra - noise_var_intra
        unbiased_cross = raw_var_cross - noise_var_cross

        def _exact_vec_loo_unbiased(X_mat: np.ndarray, nv_fallback: float) -> np.ndarray:
            Xc = X_mat - X_mat.mean(axis=1, keepdims=True)
            E = float(Xc.shape[1])
            row_sq = np.sum(Xc * Xc, axis=1)
            tot_sq = float(np.sum(row_sq))
            T_vec = np.sum(Xc, axis=0, keepdims=True)
            nk = n_s - 1
            m_loo = (T_vec - Xc) / float(nk)
            var_m_loo = np.sum(m_loo * m_loo, axis=1) / E
            if nk >= 2:
                sum_e_var = ((tot_sq - row_sq) - float(nk) * np.sum(m_loo * m_loo, axis=1)) / E
                nv_loo = sum_e_var / float(nk * (nk - 1))
            else:
                nv_loo = np.full(n_s, nv_fallback, dtype=np.float64)
            return var_m_loo - nv_loo

        loo_intra = _exact_vec_loo_unbiased(dfc_sub_net[:, intra_mask], noise_var_intra)
        loo_cross = _exact_vec_loo_unbiased(dfc_sub_net[:, cross_mask], noise_var_cross)

        pseudo_intra = n_s * unbiased_intra - (n_s - 1) * loo_intra
        pseudo_cross = n_s * unbiased_cross - (n_s - 1) * loo_cross
        se_intra = max(float(np.sqrt(np.var(pseudo_intra, ddof=1) / n_s)), 0.5 * noise_var_intra, 1.0e-4)
        se_cross = max(float(np.sqrt(np.var(pseudo_cross, ddof=1) / n_s)), 0.5 * noise_var_cross, 1.0e-4)
    else:
        noise_var_intra = noise_var_cross = 0.0
        unbiased_intra, unbiased_cross = raw_var_intra, raw_var_cross
        pseudo_intra = pseudo_cross = None
        se_intra = max(raw_var_intra, 1.0e-3)
        se_cross = max(raw_var_cross, 1.0e-3)

    return {
        "raw_var_intra": raw_var_intra,
        "raw_var_cross": raw_var_cross,
        "noise_var_intra": noise_var_intra,
        "noise_var_cross": noise_var_cross,
        "unbiased_var_intra": unbiased_intra,
        "unbiased_var_cross": unbiased_cross,
        "se_intra": se_intra,
        "se_cross": se_cross,
        "pseudo_intra": pseudo_intra,
        "pseudo_cross": pseudo_cross,
    }


@dataclass
class V9CohortObservation:

    cohort_id: str
    baseline: V9Baseline
    segments: list[V9SegmentSpec]
    eval_indices: list[int]
    pre_indices: list[int]
    fc0_obs: np.ndarray
    alff_obs: np.ndarray
    fc_lag_asym_obs: np.ndarray
    obs_u_ext: list[np.ndarray] | None = None
    has_active_obs_drive: bool = False
    subject_fc0_obs: np.ndarray | None = None
    subject_alff_obs: np.ndarray | None = None
    subject_fc_lag_asym_obs: np.ndarray | None = None
    subject_fc0_rtm_pred: np.ndarray | None = None
    fc0_rtm_pred: np.ndarray | None = None
    subject_eb_twins: list[V9Baseline] | None = None
    subject_rhos: np.ndarray | None = None
    subject_cluster_keys: list[tuple[str, str]] | None = None
    b_stim_signed: np.ndarray | None = None
    is_focal_neuromod: bool = False
    kappa_0: float = 0.50
    target_nodes: list[int] | None = None
    tr_sec: float | None = None
    n_effective_scans: int = 1
    channel_weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    baseline_difference: bool = True

    def get_active_nodes(self) -> np.ndarray:
        if self.target_nodes is not None and len(self.target_nodes) > 0:
            return np.asarray(sorted(set(int(x) for x in self.target_nodes)), dtype=int)
        acc = np.zeros(self.baseline.n_rois, dtype=np.float64)
        for seg in self.segments:
            acc = np.maximum(acc, np.abs(seg.u_ext_active - 1.0))
        return np.flatnonzero(acc > 1.0e-6)

    def get_rtm_corrected_fc0(self) -> tuple[np.ndarray, np.ndarray | None]:
        ev = np.asarray(self.eval_indices, dtype=int)
        if self.subject_fc0_obs is not None:
            sfc = self.subject_fc0_obs.copy()
            if self.subject_fc0_rtm_pred is not None:
                for t in ev:
                    sfc[:, t] = sfc[:, t] - self.subject_fc0_rtm_pred
            elif self.fc0_rtm_pred is not None:
                for t in ev:
                    sfc[:, t] = sfc[:, t] - self.fc0_rtm_pred[None, :, :]
            return sfc.mean(axis=0), sfc
        fc = self.fc0_obs.copy()
        if self.fc0_rtm_pred is not None:
            for t in ev:
                fc[t] = fc[t] - self.fc0_rtm_pred
        return fc, None

    def get_cluster_keys(self) -> list[tuple[str, str]]:
        n_s = int(self.subject_fc0_obs.shape[0]) if self.subject_fc0_obs is not None else 1
        if self.subject_cluster_keys is not None and len(self.subject_cluster_keys) == n_s:
            return list(self.subject_cluster_keys)
        return [(self.cohort_id, f"s{i:03d}") for i in range(n_s)]


@dataclass
class V9NestedModelFit:
    model_name: str
    k: int
    free_params: tuple[str, ...]
    params: V9Parameters
    rss: float
    chi2: float
    delta_chi2_vs_rtm: float
    bic: float
    ebic: float
    delta_bic_vs_rtm: float
    delta_ebic_vs_rtm: float
    r2_projected: float
    n_fev: int


@dataclass
class V9InversionConfig:
    eta_max: float = 4.0
    alpha_max: float = 12.0
    beta_max: float = 4.0
    gamma_max: float = 4.0
    max_nfev_per_start: int = 28
    diff_step: float = 1.0e-3
    single_baseline_alff_floor: float = 0.05
    redistr_channel_weight: float = 1.0
    bic_min_penalty_per_param: float = 6.0
    min_active_param: float = 0.02
    n_bootstrap: int = 500
    bootstrap_seed: int = 202691
    n_workers: int = 1


@dataclass
class V9NestedInversionResult:
    winner_bic: str
    winner_ebic: str
    best_params: V9Parameters
    projected_noise_var: float
    bic_penalty_per_param: float
    n_effective_scans: int
    models: dict[str, V9NestedModelFit]
    lrt_tests: dict[str, dict[str, float]]
    bootstrap_ci_95: dict[str, tuple[float, float]]
    channel_scale_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    redistribution_diagnostics: list[dict[str, Any]] = field(default_factory=list)


def calibrate_v9_cohort_channel_scales(
    cohort: V9CohortObservation,
    fc0_corr: np.ndarray,
    subj_fc0_corr: np.ndarray | None,
    frozen_traj: V9Trajectory,
    triu_idx: tuple[np.ndarray, np.ndarray],
    single_baseline_alff_floor: float = 0.05,
) -> tuple[tuple[float, float, float], dict[str, Any]]:
    pre = np.asarray(cohort.pre_indices, dtype=int)
    ev = np.asarray(cohort.eval_indices, dtype=int)
    mult = float(np.sqrt(max(len(ev), 1)))

    if len(pre) >= 1:
        r_fc0 = (fc0_corr[pre] - frozen_traj.FC0[pre])[:, triu_idx[0], triu_idx[1]]
        r_alff = np.log(np.maximum(cohort.alff_obs[pre], 1.0e-12)) - np.log(np.maximum(frozen_traj.ALFF[pre], 1.0e-12))
        r_asym = (cohort.fc_lag_asym_obs[pre] - frozen_traj.FC_lag_asym[pre])[:, triu_idx[0], triu_idx[1]]
        pre_fc0 = float(np.sqrt(np.mean(r_fc0**2)))
        pre_alff = float(np.sqrt(np.mean(r_alff**2)))
        pre_asym = float(np.sqrt(np.mean(r_asym**2)))
    else:
        pre_fc0, pre_alff, pre_asym = 0.05, 0.08, 0.03

    sem_fc0 = sem_alff = sem_asym = 0.0
    n_subj = 0
    if subj_fc0_corr is not None and subj_fc0_corr.shape[0] >= 2:
        n_subj = int(subj_fc0_corr.shape[0])
        if cohort.baseline_difference and len(pre) > 0:
            s_fc0_arr = (subj_fc0_corr[:, ev].mean(axis=1) - subj_fc0_corr[:, pre].mean(axis=1))[:, triu_idx[0], triu_idx[1]]
            log_a = np.log(np.maximum(cohort.subject_alff_obs, 1.0e-12))
            s_alff_arr = log_a[:, ev].mean(axis=1) - log_a[:, pre].mean(axis=1)
            s_asym_arr = (
                cohort.subject_fc_lag_asym_obs[:, ev].mean(axis=1)
                - cohort.subject_fc_lag_asym_obs[:, pre].mean(axis=1)
            )[:, triu_idx[0], triu_idx[1]]
        else:
            s_fc0_arr = subj_fc0_corr[:, ev].mean(axis=1)[:, triu_idx[0], triu_idx[1]]
            s_alff_arr = np.log(np.maximum(cohort.subject_alff_obs[:, ev], 1.0e-12)).mean(axis=1)
            s_asym_arr = cohort.subject_fc_lag_asym_obs[:, ev].mean(axis=1)[:, triu_idx[0], triu_idx[1]]

        sem_fc0 = float(np.sqrt(np.mean(np.var(s_fc0_arr, axis=0, ddof=1)) / n_subj)) * mult
        sem_alff = float(np.sqrt(np.mean(np.var(s_alff_arr, axis=0, ddof=1)) / n_subj)) * mult
        sem_asym = float(np.sqrt(np.mean(np.var(s_asym_arr, axis=0, ddof=1)) / n_subj)) * mult

    if n_subj >= 2:
        if len(pre) == 1:
            s_fc0 = max(sem_fc0, 1.0e-3)
            s_alff = max(sem_alff, single_baseline_alff_floor)
            s_asym = max(sem_asym, 1.0e-3)
        else:
            s_fc0 = max(pre_fc0, sem_fc0, 1.0e-3)
            s_alff = max(pre_alff, sem_alff, 1.0e-3)
            s_asym = max(pre_asym, sem_asym, 1.0e-3)
    else:
        alff_floor = single_baseline_alff_floor if len(pre) == 1 else 1.0e-3
        s_fc0 = max(pre_fc0, 1.0e-3)
        s_alff = max(pre_alff, alff_floor)
        s_asym = max(pre_asym, 1.0e-3)

    return (s_fc0, s_alff, s_asym), {
        "cohort_id": cohort.cohort_id,
        "n_subjects": n_subj,
        "n_pre": int(len(pre)),
        "n_eval": int(len(ev)),
        "final_scales": [round(s_fc0, 5), round(s_alff, 5), round(s_asym, 5)],
    }


def extract_v9_delta_vector(
    fc0: np.ndarray,
    alff: np.ndarray,
    fc_asym: np.ndarray,
    frz_fc0: np.ndarray,
    frz_alff: np.ndarray,
    frz_asym: np.ndarray,
    eval_indices: list[int],
    scales: tuple[float, float, float],
    channel_weights: tuple[float, float, float, float],
    triu_idx: tuple[np.ndarray, np.ndarray],
    intra_mask: np.ndarray,
    cross_mask: np.ndarray,
    redistr_se: tuple[float, float],
    redistr_leverage: float,
    pre_indices: list[int] | None = None,
    baseline_difference: bool = True,
    override_redistr_vals: tuple[float, float] | None = None,
) -> np.ndarray:
    idx = np.asarray(eval_indices, dtype=int)
    s_fc0, s_alff, s_asym = scales
    c_fc0, c_alff, c_asym, c_red = channel_weights

    log_alff = np.log(np.maximum(alff, 1.0e-12))
    log_alff_frz = np.log(np.maximum(frz_alff, 1.0e-12))

    if baseline_difference and pre_indices:
        pre = np.asarray(pre_indices, dtype=int)
        obs_dfc0 = fc0[idx] - fc0[pre].mean(axis=0, keepdims=True)
        frz_dfc0 = frz_fc0[idx] - frz_fc0[pre].mean(axis=0, keepdims=True)
        d_fc0 = (obs_dfc0 - frz_dfc0)[:, triu_idx[0], triu_idx[1]] / s_fc0 * c_fc0

        obs_dalff = log_alff[idx] - log_alff[pre].mean(axis=0, keepdims=True)
        frz_dalff = log_alff_frz[idx] - log_alff_frz[pre].mean(axis=0, keepdims=True)
        d_alff = (obs_dalff - frz_dalff) / s_alff * c_alff

        obs_dasym = fc_asym[idx] - fc_asym[pre].mean(axis=0, keepdims=True)
        frz_dasym = frz_asym[idx] - frz_asym[pre].mean(axis=0, keepdims=True)
        d_asym = (obs_dasym - frz_dasym)[:, triu_idx[0], triu_idx[1]] / s_asym * c_asym

        net_dfc0_mean = (obs_dfc0.mean(axis=0) - frz_dfc0.mean(axis=0))[triu_idx]
    else:
        d_fc0 = (fc0[idx] - frz_fc0[idx])[:, triu_idx[0], triu_idx[1]] / s_fc0 * c_fc0
        d_alff = (log_alff[idx] - log_alff_frz[idx]) / s_alff * c_alff
        d_asym = (fc_asym[idx] - frz_asym[idx])[:, triu_idx[0], triu_idx[1]] / s_asym * c_asym
        net_dfc0_mean = (fc0[idx].mean(axis=0) - frz_fc0[idx].mean(axis=0))[triu_idx]

    if override_redistr_vals is not None:
        v_intra, v_cross = override_redistr_vals
    else:
        v_intra = float(np.var(net_dfc0_mean[intra_mask]))
        v_cross = float(np.var(net_dfc0_mean[cross_mask]))

    red_vec = np.array(
        [
            redistr_leverage * c_red * (v_intra / max(redistr_se[0], 1.0e-6)),
            redistr_leverage * c_red * (v_cross / max(redistr_se[1], 1.0e-6)),
        ],
        dtype=np.float64,
    )

    n_t = len(idx)
    if n_t >= 4:
        mid = n_t // 2
        w1, w2 = float(np.sqrt(mid)), float(np.sqrt(n_t - mid))
        return np.concatenate(
            [
                w1 * d_fc0[:mid].mean(axis=0), w1 * d_alff[:mid].mean(axis=0), w1 * d_asym[:mid].mean(axis=0),
                w2 * d_fc0[mid:].mean(axis=0), w2 * d_alff[mid:].mean(axis=0), w2 * d_asym[mid:].mean(axis=0),
                red_vec,
            ]
        )
    w_all = float(np.sqrt(max(n_t, 1)))
    return np.concatenate([w_all * d_fc0.mean(axis=0), w_all * d_alff.mean(axis=0), w_all * d_asym.mean(axis=0), red_vec])


def _extract_raw_channel_blocks(
    fc0: np.ndarray,
    alff: np.ndarray,
    asym: np.ndarray,
    frz_fc0: np.ndarray,
    frz_alff: np.ndarray,
    frz_asym: np.ndarray,
    eval_indices: list[int],
    pre_indices: list[int],
    triu: tuple[np.ndarray, np.ndarray],
    intra_m: np.ndarray,
    cross_m: np.ndarray,
    baseline_difference: bool = True,
) -> tuple[list[np.ndarray], np.ndarray]:
    idx = np.asarray(eval_indices, dtype=int)
    la, laf = np.log(np.maximum(alff, 1.0e-12)), np.log(np.maximum(frz_alff, 1.0e-12))
    if baseline_difference and pre_indices:
        pre = np.asarray(pre_indices, dtype=int)
        dfc0 = (fc0[idx] - fc0[pre].mean(axis=0, keepdims=True)) - (frz_fc0[idx] - frz_fc0[pre].mean(axis=0, keepdims=True))
        dal = (la[idx] - la[pre].mean(axis=0, keepdims=True)) - (laf[idx] - laf[pre].mean(axis=0, keepdims=True))
        das = (asym[idx] - asym[pre].mean(axis=0, keepdims=True)) - (frz_asym[idx] - frz_asym[pre].mean(axis=0, keepdims=True))
    else:
        dfc0 = fc0[idx] - frz_fc0[idx]
        dal = la[idx] - laf[idx]
        das = asym[idx] - frz_asym[idx]
    f_triu = dfc0[:, triu[0], triu[1]]
    a_triu = das[:, triu[0], triu[1]]
    net_m = dfc0.mean(axis=0)[triu]
    red = np.array([float(np.var(net_m[intra_m])), float(np.var(net_m[cross_m]))], dtype=np.float64)
    n_t = len(idx)
    if n_t >= 4:
        mid = n_t // 2
        w1, w2 = float(np.sqrt(mid)), float(np.sqrt(n_t - mid))
        blocks = [
            w1 * f_triu[:mid].mean(axis=0), w1 * dal[:mid].mean(axis=0), w1 * a_triu[:mid].mean(axis=0),
            w2 * f_triu[mid:].mean(axis=0), w2 * dal[mid:].mean(axis=0), w2 * a_triu[mid:].mean(axis=0),
        ]
    else:
        w = float(np.sqrt(max(n_t, 1)))
        blocks = [w * f_triu.mean(axis=0), w * dal.mean(axis=0), w * a_triu.mean(axis=0)]
    return blocks, red


def _pre_scan_residual_vectors(
    cohort: V9CohortObservation,
    fc0_corr: np.ndarray,
    subj_fc0_corr: np.ndarray | None,
    frozen_traj: V9Trajectory,
    scales: tuple[float, float, float],
    triu_idx: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    pre = np.asarray(cohort.pre_indices, dtype=int)
    s_fc0, s_alff, s_asym = scales
    c_fc0, c_alff, c_asym, _ = cohort.channel_weights
    use_two_bins = len(cohort.eval_indices) >= 4
    red_pad = np.zeros(2, dtype=np.float64)
    vecs: list[np.ndarray] = []

    if subj_fc0_corr is not None and subj_fc0_corr.shape[0] >= 2:
        ns = subj_fc0_corr.shape[0]
        inv_s = 1.0 / np.sqrt(ns)
        for s_idx in range(ns):
            for t in pre:
                v_fc0 = (subj_fc0_corr[s_idx, t] - frozen_traj.FC0[t])[triu_idx] / s_fc0 * c_fc0 * inv_s
                v_alff = (
                    np.log(np.maximum(cohort.subject_alff_obs[s_idx, t], 1.0e-12))
                    - np.log(np.maximum(frozen_traj.ALFF[t], 1.0e-12))
                ) / s_alff * c_alff * inv_s
                v_asym = (cohort.subject_fc_lag_asym_obs[s_idx, t] - frozen_traj.FC_lag_asym[t])[triu_idx] / s_asym * c_asym * inv_s
                base = np.concatenate([v_fc0, v_alff, v_asym])
                vecs.append(np.concatenate([base, base, red_pad]) if use_two_bins else np.concatenate([base, red_pad]))
    else:
        for t in pre:
            v_fc0 = (fc0_corr[t] - frozen_traj.FC0[t])[triu_idx] / s_fc0 * c_fc0
            v_alff = (
                np.log(np.maximum(cohort.alff_obs[t], 1.0e-12))
                - np.log(np.maximum(frozen_traj.ALFF[t], 1.0e-12))
            ) / s_alff * c_alff
            v_asym = (cohort.fc_lag_asym_obs[t] - frozen_traj.FC_lag_asym[t])[triu_idx] / s_asym * c_asym
            base = np.concatenate([v_fc0, v_alff, v_asym])
            vecs.append(np.concatenate([base, base, red_pad]) if use_two_bins else np.concatenate([base, red_pad]))
    return np.stack(vecs, axis=0) if vecs else np.zeros((0, 0), dtype=np.float64)


_V9_POOL: dict[str, Any] = {}


def _init_v9_worker(payload: dict[str, Any]) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _V9_POOL.clear()
    _V9_POOL.update(payload)
    _V9_POOL["op"] = V9TwoStageSTCOperator(
        V9OperatorConfig(**payload["op_cfg_dict"]),
        max_doubling_iters=payload["max_doubling_iters"],
        tol=payload["tol"],
    )


def _eval_cohort_task(task: tuple[int, dict[str, Any], bool]) -> np.ndarray:
    idx, p_dict, is_lin2r = task
    c = _V9_POOL["cohorts"][idx]
    op: V9TwoStageSTCOperator = _V9_POOL["op"]
    c_len = _V9_POOL["causal_lens"][idx]
    params = V9Parameters(**p_dict)
    if is_lin2r:
        traj = op.rollout_linear_two_rate(
            c["baseline"], c["segments"][: c_len - 1], params,
            obs_u_ext=None if c["obs_u_ext"] is None else c["obs_u_ext"][:c_len],
            sample_tr_sec=c["tr_sec"], lag_readout_indices=c["eval_set"],
        )
    else:
        traj = op.rollout(
            c["baseline"], c["segments"][: c_len - 1], params,
            obs_u_ext=None if c["obs_u_ext"] is None else c["obs_u_ext"][:c_len],
            sample_tr_sec=c["tr_sec"], lag_readout_indices=c["eval_set"],
        )
    return extract_v9_delta_vector(
        traj.FC0, traj.ALFF, traj.FC_lag_asym,
        c["frz_fc0"], c["frz_alff"], c["frz_asym"],
        c["eval_indices"], c["scales"], c["channel_weights"], c["triu_idx"],
        c["intra_m"], c["cross_m"], c["r_se"], c["r_lev"],
        pre_indices=c["pre_indices"], baseline_difference=c["baseline_difference"],
    )


def _eval_manifold_grid_task(task: tuple[Any, dict[str, Any], bool]) -> tuple[Any, list[tuple[list[np.ndarray], np.ndarray]]]:
    key, p_dict, is_lin2r = task
    op: V9TwoStageSTCOperator = _V9_POOL["op"]
    cohs = _V9_POOL["cohorts"]
    params = V9Parameters(**p_dict)
    out = []
    for i, c in enumerate(cohs):
        c_len = _V9_POOL["causal_lens"][i]
        if is_lin2r:
            tr = op.rollout_linear_two_rate(
                c["baseline"], c["segments"][: c_len - 1], params,
                obs_u_ext=None if c["obs_u_ext"] is None else c["obs_u_ext"][:c_len],
                sample_tr_sec=c["tr_sec"], lag_readout_indices=c["eval_set"],
            )
        else:
            tr = op.rollout(
                c["baseline"], c["segments"][: c_len - 1], params,
                obs_u_ext=None if c["obs_u_ext"] is None else c["obs_u_ext"][:c_len],
                sample_tr_sec=c["tr_sec"], lag_readout_indices=c["eval_set"],
            )
        blks, red = _extract_raw_channel_blocks(
            tr.FC0, tr.ALFF, tr.FC_lag_asym,
            c["frz_fc0"], c["frz_alff"], c["frz_asym"],
            c["eval_indices"], c["pre_indices"], c["triu_idx"],
            c["intra_m"], c["cross_m"], baseline_difference=c["baseline_difference"],
        )
        out.append(([b.astype(np.float32) for b in blks], red))
    return key, out


def _compute_projected_noise_var(
    cohorts: list[V9CohortObservation],
    ctx: dict[str, Any],
    U_pool: np.ndarray,
    seed: int,
) -> tuple[float, list[np.ndarray | None]]:
    d_pool = U_pool.shape[1]
    rng = np.random.default_rng(seed)
    pre_res_by_cohort = ctx["pre_res_by_cohort"]
    has_pre_multi = all(
        arr.ndim == 2 and arr.shape[0] >= 2 and len(coh.pre_indices) >= 2
        for coh, arr in zip(cohorts, pre_res_by_cohort)
    )
    v_proj_pre = 0.0
    if has_pre_multi:
        n_mc = 400
        proj_samples = np.empty((n_mc, d_pool), dtype=np.float64)
        for b in range(n_mc):
            eps_parts = []
            for coh, arr in zip(cohorts, pre_res_by_cohort):
                if len(coh.eval_indices) >= 4:
                    i1 = rng.integers(0, arr.shape[0])
                    i2 = rng.integers(0, arr.shape[0])
                    cl = (arr.shape[1] - 2) // 2
                    e_c = np.concatenate([arr[i1, :cl], arr[i2, cl : 2 * cl], arr[i1, -2:]])
                else:
                    e_c = arr[rng.integers(0, arr.shape[0])]
                eps_parts.append(e_c)
            proj_samples[b] = U_pool.T @ np.concatenate(eps_parts)
        v_proj_pre = float(np.mean(np.sum(proj_samples**2, axis=1)) / d_pool)

    subj_vecs_by_coh: list[np.ndarray | None] = []
    v_proj_subj_sem = 0.0
    has_all_subj = True
    for i, coh in enumerate(cohorts):
        frz = ctx["frozen_trajs"][i]
        scales, triu_idx = ctx["scales_list"][i], ctx["triu_list"][i]
        intra_m, cross_m = ctx["masks_list"][i]
        rstat, r_lev, sl = ctx["red_stats_list"][i], ctx["red_lev_list"][i], ctx["coh_slices"][i]
        subj_fc0_corr = ctx["subj_fc0_corr_list"][i]
        if subj_fc0_corr is not None and subj_fc0_corr.shape[0] >= 2:
            ns = subj_fc0_corr.shape[0]
            p_i, p_c = rstat["pseudo_intra"], rstat["pseudo_cross"]
            sv = np.stack(
                [
                    extract_v9_delta_vector(
                        subj_fc0_corr[s], coh.subject_alff_obs[s], coh.subject_fc_lag_asym_obs[s],
                        frz.FC0, frz.ALFF, frz.FC_lag_asym,
                        coh.eval_indices, scales, coh.channel_weights, triu_idx,
                        intra_m, cross_m, (rstat["se_intra"], rstat["se_cross"]), r_lev,
                        pre_indices=coh.pre_indices, baseline_difference=coh.baseline_difference,
                        override_redistr_vals=(float(p_i[s]), float(p_c[s])) if p_i is not None else None,
                    )
                    for s in range(ns)
                ],
                axis=0,
            )
            subj_vecs_by_coh.append(sv)
            q_sv = sv @ U_pool[sl, :]
            q_c = q_sv - q_sv.mean(axis=0, keepdims=True)
            v_proj_subj_sem += float(np.sum(q_c**2) / (ns * (ns - 1) * d_pool))
        else:
            subj_vecs_by_coh.append(None)
            has_all_subj = False

    if has_pre_multi and has_all_subj:
        v_proj = max(v_proj_pre, v_proj_subj_sem)
    elif has_all_subj:
        v_proj = v_proj_subj_sem
    elif has_pre_multi:
        v_proj = v_proj_pre
    else:
        v_proj = float(np.var(ctx["y_obs"]))

    return max(v_proj, 1.0e-6), subj_vecs_by_coh


class V9NestedInverter:

    def __init__(
        self,
        op_config: V9OperatorConfig | None = None,
        inv_config: V9InversionConfig | None = None,
        max_doubling_iters: int = 24,
        tol: float = 1.0e-10,
    ) -> None:
        self.op_cfg = op_config or V9OperatorConfig()
        self.inv_cfg = inv_config or V9InversionConfig()
        self.max_doubling_iters = int(max_doubling_iters)
        self.tol = float(tol)
        self.op = V9TwoStageSTCOperator(self.op_cfg, max_doubling_iters=self.max_doubling_iters, tol=self.tol)

    def _null_params(self) -> V9Parameters:
        return V9Parameters(eta=0.0, alpha=0.0, beta=0.0, gamma=0.0, rho=0.5)

    def prepare_context(
        self,
        cohorts: list[V9CohortObservation],
        reuse_frozen_trajs: list[V9Trajectory] | None = None,
    ) -> dict[str, Any]:
        p_null = self._null_params()
        frozen_trajs, scales_list, triu_list, masks_list = [], [], [], []
        red_stats_list, red_lev_list, scale_diags = [], [], []
        y_parts, pre_res_by_cohort, causal_lens, eval_sets = [], [], [], []
        fc0_corr_list, subj_fc0_corr_list = [], []

        for ci, coh in enumerate(cohorts):
            n = coh.baseline.n_rois
            triu_idx = np.triu_indices(n, k=1)
            tr = coh.baseline.tr_sec if coh.tr_sec is None else coh.tr_sec
            c_len = max(max(coh.eval_indices), max(coh.pre_indices)) + 1
            ev_set = set(coh.pre_indices) | set(coh.eval_indices)
            causal_lens.append(c_len)
            eval_sets.append(ev_set)

            fc0_corr, subj_fc0_corr = coh.get_rtm_corrected_fc0()
            fc0_corr_list.append(fc0_corr)
            subj_fc0_corr_list.append(subj_fc0_corr)

            if reuse_frozen_trajs is not None:
                frz = reuse_frozen_trajs[ci]
            else:
                frz = self.op.rollout(
                    coh.baseline, coh.segments[: c_len - 1], p_null,
                    obs_u_ext=None if coh.obs_u_ext is None else coh.obs_u_ext[:c_len],
                    sample_tr_sec=tr, lag_readout_indices=ev_set,
                )
            scales, sdiag = calibrate_v9_cohort_channel_scales(
                coh, fc0_corr, subj_fc0_corr, frz, triu_idx,
                single_baseline_alff_floor=self.inv_cfg.single_baseline_alff_floor,
            )
            intra_m, cross_m = circuit_edge_masks(n, triu_idx, coh.get_active_nodes())
            rstat = compute_unbiased_redistribution_stats(
                fc0_corr, subj_fc0_corr, frz.FC0,
                coh.eval_indices, coh.pre_indices, triu_idx, intra_m, cross_m, coh.baseline_difference,
            )
            r_lev = float(np.sqrt(max(n / 2.0, 1.0)) * self.inv_cfg.redistr_channel_weight)
            r_se = (rstat["se_intra"], rstat["se_cross"])

            y_c = extract_v9_delta_vector(
                fc0_corr, coh.alff_obs, coh.fc_lag_asym_obs,
                frz.FC0, frz.ALFF, frz.FC_lag_asym,
                coh.eval_indices, scales, coh.channel_weights, triu_idx,
                intra_m, cross_m, r_se, r_lev,
                pre_indices=coh.pre_indices,
                baseline_difference=coh.baseline_difference,
                override_redistr_vals=(rstat["unbiased_var_intra"], rstat["unbiased_var_cross"]),
            )
            frozen_trajs.append(frz)
            scales_list.append(scales)
            triu_list.append(triu_idx)
            masks_list.append((intra_m, cross_m))
            red_stats_list.append(rstat)
            red_lev_list.append(r_lev)
            scale_diags.append(sdiag)
            y_parts.append(y_c)
            pre_res_by_cohort.append(_pre_scan_residual_vectors(coh, fc0_corr, subj_fc0_corr, frz, scales, triu_idx))

        y_obs = np.concatenate(y_parts)
        coh_slices: list[slice] = []
        pos = 0
        for yp in y_parts:
            coh_slices.append(slice(pos, pos + len(yp)))
            pos += len(yp)

        return {
            "cohorts": cohorts,
            "frozen_trajs": frozen_trajs,
            "scales_list": scales_list,
            "triu_list": triu_list,
            "masks_list": masks_list,
            "red_stats_list": red_stats_list,
            "red_lev_list": red_lev_list,
            "scale_diags": scale_diags,
            "y_obs": y_obs,
            "y_dim": len(y_obs),
            "coh_slices": coh_slices,
            "pre_res_by_cohort": pre_res_by_cohort,
            "causal_lens": causal_lens,
            "eval_sets": eval_sets,
            "fc0_corr_list": fc0_corr_list,
            "subj_fc0_corr_list": subj_fc0_corr_list,
        }

    def _build_worker_payload(self, cohorts: list[V9CohortObservation], ctx: dict[str, Any]) -> dict[str, Any]:
        worker_cohs = []
        for i, coh in enumerate(cohorts):
            frz = ctx["frozen_trajs"][i]
            rstat = ctx["red_stats_list"][i]
            intra_m, cross_m = ctx["masks_list"][i]
            worker_cohs.append(
                {
                    "baseline": coh.baseline,
                    "segments": coh.segments,
                    "obs_u_ext": coh.obs_u_ext,
                    "tr_sec": coh.baseline.tr_sec if coh.tr_sec is None else coh.tr_sec,
                    "eval_set": ctx["eval_sets"][i],
                    "eval_indices": coh.eval_indices,
                    "pre_indices": coh.pre_indices,
                    "scales": ctx["scales_list"][i],
                    "channel_weights": coh.channel_weights,
                    "triu_idx": ctx["triu_list"][i],
                    "intra_m": intra_m,
                    "cross_m": cross_m,
                    "r_se": (rstat["se_intra"], rstat["se_cross"]),
                    "r_lev": ctx["red_lev_list"][i],
                    "baseline_difference": coh.baseline_difference,
                    "frz_fc0": frz.FC0,
                    "frz_alff": frz.ALFF,
                    "frz_asym": frz.FC_lag_asym,
                }
            )
        return {
            "op_cfg_dict": self.op_cfg.model_dump(),
            "max_doubling_iters": self.max_doubling_iters,
            "tol": self.tol,
            "cohorts": worker_cohs,
            "causal_lens": ctx["causal_lens"],
        }

    def _make_batch_evaluator(
        self, ctx: dict[str, Any], pool: ProcessPoolExecutor | None
    ) -> Any:
        cohorts = ctx["cohorts"]
        n_coh = len(cohorts)
        y_dim = ctx["y_dim"]

        def eval_batch(params_list: list[V9Parameters], is_lin2r: bool = False) -> list[np.ndarray]:
            if not params_list:
                return []
            if pool is None or is_lin2r:
                out: list[np.ndarray] = []
                for params in params_list:
                    if params.is_null():
                        out.append(np.zeros(y_dim, dtype=np.float64))
                        continue
                    parts = []
                    for i, coh in enumerate(cohorts):
                        c_len = ctx["causal_lens"][i]
                        tr = coh.baseline.tr_sec if coh.tr_sec is None else coh.tr_sec
                        if is_lin2r:
                            traj = self.op.rollout_linear_two_rate(
                                coh.baseline, coh.segments[: c_len - 1], params,
                                obs_u_ext=None if coh.obs_u_ext is None else coh.obs_u_ext[:c_len],
                                sample_tr_sec=tr, lag_readout_indices=ctx["eval_sets"][i],
                            )
                        else:
                            traj = self.op.rollout(
                                coh.baseline, coh.segments[: c_len - 1], params,
                                obs_u_ext=None if coh.obs_u_ext is None else coh.obs_u_ext[:c_len],
                                sample_tr_sec=tr, lag_readout_indices=ctx["eval_sets"][i],
                            )
                        frz = ctx["frozen_trajs"][i]
                        rstat = ctx["red_stats_list"][i]
                        intra_m, cross_m = ctx["masks_list"][i]
                        parts.append(
                            extract_v9_delta_vector(
                                traj.FC0, traj.ALFF, traj.FC_lag_asym,
                                frz.FC0, frz.ALFF, frz.FC_lag_asym,
                                coh.eval_indices, ctx["scales_list"][i], coh.channel_weights,
                                ctx["triu_list"][i], intra_m, cross_m,
                                (rstat["se_intra"], rstat["se_cross"]), ctx["red_lev_list"][i],
                                pre_indices=coh.pre_indices, baseline_difference=coh.baseline_difference,
                            )
                        )
                    out.append(np.concatenate(parts))
                return out

            tasks: list[tuple[int, dict[str, Any], bool]] = []
            non_null_indices: list[int] = []
            for pi, params in enumerate(params_list):
                if params.is_null():
                    continue
                non_null_indices.append(pi)
                pd = params.model_dump()
                for ci in range(n_coh):
                    tasks.append((ci, pd, False))
            flat_results = list(pool.map(_eval_cohort_task, tasks))
            out = [np.zeros(y_dim, dtype=np.float64) for _ in params_list]
            ptr = 0
            for pi in non_null_indices:
                out[pi] = np.concatenate(flat_results[ptr : ptr + n_coh])
                ptr += n_coh
            return out

        return eval_batch

    def invert(
        self,
        cohorts: list[V9CohortObservation],
        fit_m4_m5: bool = True,
        run_bootstrap: bool = False,
        warm_starts: dict[str, list[V9Parameters]] | None = None,
    ) -> V9NestedInversionResult:
        ctx = self.prepare_context(cohorts)
        y_obs: np.ndarray = ctx["y_obs"]
        pool: ProcessPoolExecutor | None = None
        if self.inv_cfg.n_workers > 1:
            payload = self._build_worker_payload(cohorts, ctx)
            pool = ProcessPoolExecutor(
                max_workers=int(self.inv_cfg.n_workers),
                initializer=_init_v9_worker,
                initargs=(payload,),
            )

        try:
            eval_batch = self._make_batch_evaluator(ctx, pool)
            p_probe = V9Parameters(eta=1.0, alpha=2.2, beta=0.9, gamma=0.8, rho=0.5)
            basis_params = [
                V9Parameters(eta=0.0, alpha=0.0, beta=0.0, gamma=0.8, rho=0.5),
                V9Parameters(eta=1.0, alpha=0.0, beta=0.0, gamma=0.0, rho=0.5),
                V9Parameters(eta=1.0, alpha=2.2, beta=0.0, gamma=0.0, rho=0.5),
                V9Parameters(eta=1.0, alpha=2.2, beta=0.9, gamma=0.8, rho=0.1),
                V9Parameters(eta=1.0, alpha=2.2, beta=0.9, gamma=0.8, rho=0.9),
                p_probe,
            ]
            B_mat = np.column_stack(eval_batch(basis_params, is_lin2r=False))
            U_raw, s_raw, _ = np.linalg.svd(B_mat, full_matrices=False)
            keep_r = min(max(5, int(np.sum(s_raw > 1.0e-6 * max(s_raw[0], 1.0e-12)))), U_raw.shape[1], 6)
            U_pool = U_raw[:, :keep_r]

            v_proj, subj_vecs_by_coh = _compute_projected_noise_var(cohorts, ctx, U_pool, self.inv_cfg.bootstrap_seed)
            n_eff = int(sum(max(int(c.n_effective_scans), 1) for c in cohorts))
            bic_pen = max(math.log(max(n_eff, 2)), float(self.inv_cfg.bic_min_penalty_per_param))

            rss_null = float(np.sum(y_obs**2))
            chi2_null = rss_null / v_proj
            ebic_null = compute_chen_chen_ebic(chi2_null, 0, bic_pen)

            models: dict[str, V9NestedModelFit] = {
                "M0_RTM": V9NestedModelFit(
                    model_name="M0_RTM", k=0, free_params=(), params=self._null_params(),
                    rss=rss_null, chi2=chi2_null, delta_chi2_vs_rtm=0.0,
                    bic=chi2_null, ebic=ebic_null, delta_bic_vs_rtm=0.0, delta_ebic_vs_rtm=0.0,
                    r2_projected=0.0, n_fev=1,
                )
            }

            bounds_map = {
                "eta": (0.0, self.inv_cfg.eta_max),
                "alpha": (0.0, self.inv_cfg.alpha_max),
                "beta": (0.0, self.inv_cfg.beta_max),
                "gamma": (0.0, self.inv_cfg.gamma_max),
                "rho": (0.0, 1.0),
            }

            def _fit_model(
                name: str, free_names: tuple[str, ...], starts: list[V9Parameters], is_lin2r: bool = False
            ) -> V9NestedModelFit:
                lo = np.array([bounds_map[nm][0] for nm in free_names], dtype=np.float64)
                hi = np.array([bounds_map[nm][1] for nm in free_names], dtype=np.float64)
                base_p = self._null_params()
                n_fev_tot = 0
                best_rss = rss_null
                best_p = self._null_params()
                y_proj_norm2 = float(np.sum((U_pool.T @ y_obs) ** 2))

                def vec_to_p(x: np.ndarray) -> V9Parameters:
                    upd = {nm: float(np.clip(x[j], lo[j], hi[j])) for j, nm in enumerate(free_names)}
                    return base_p.model_copy(update=upd)

                start_vecs = [np.array([getattr(sp, nm) for nm in free_names], dtype=np.float64) for sp in starts]
                init_preds = eval_batch([vec_to_p(xv) for xv in start_vecs], is_lin2r=is_lin2r)
                n_fev_tot += len(start_vecs)
                order = np.argsort([float(np.sum((y_obs - yp) ** 2)) for yp in init_preds])
                for oi in order:
                    r0 = float(np.sum((y_obs - init_preds[oi]) ** 2))
                    if r0 < best_rss:
                        best_rss = r0
                        best_p = vec_to_p(start_vecs[oi])

                for oi in order[: min(2, len(order))]:
                    x0 = np.clip(start_vecs[oi], lo + 1.0e-5, hi - 1.0e-5)

                    def resid_fn(x: np.ndarray) -> np.ndarray:
                        nonlocal n_fev_tot
                        n_fev_tot += 1
                        return eval_batch([vec_to_p(x)], is_lin2r=is_lin2r)[0] - y_obs

                    def jac_fn(x: np.ndarray) -> np.ndarray:
                        nonlocal n_fev_tot
                        f0 = eval_batch([vec_to_p(x)], is_lin2r=is_lin2r)[0]
                        pts, hs = [], []
                        for j in range(len(free_names)):
                            h = max(self.inv_cfg.diff_step, abs(x[j]) * self.inv_cfg.diff_step)
                            xp = x.copy()
                            if xp[j] + h <= hi[j]:
                                xp[j] += h
                                hs.append(+h)
                            else:
                                xp[j] -= h
                                hs.append(-h)
                            pts.append(vec_to_p(xp))
                        fps = eval_batch(pts, is_lin2r=is_lin2r)
                        n_fev_tot += len(pts) + 1
                        return np.column_stack([(fps[j] - f0) / hs[j] for j in range(len(free_names))])

                    res = least_squares(
                        resid_fn, x0, jac=jac_fn, bounds=(lo, hi), method="trf",
                        ftol=1.0e-4, xtol=1.0e-4, gtol=1.0e-4,
                        max_nfev=self.inv_cfg.max_nfev_per_start,
                    )
                    r_fin = float(np.sum(res.fun**2))
                    if r_fin < best_rss:
                        best_rss = r_fin
                        best_p = vec_to_p(res.x)

                y_hat = eval_batch([best_p], is_lin2r=is_lin2r)[0]
                rss_p = float(np.sum((U_pool.T @ (y_obs - y_hat)) ** 2))
                r2_p = float(1.0 - rss_p / max(y_proj_norm2, 1.0e-12))
                k = len(free_names)
                chi2 = best_rss / v_proj
                bic = chi2 + k * bic_pen
                ebic = compute_chen_chen_ebic(chi2, k, bic_pen)
                return V9NestedModelFit(
                    model_name=name, k=k, free_params=free_names, params=best_p,
                    rss=best_rss, chi2=chi2, delta_chi2_vs_rtm=chi2_null - chi2,
                    bic=bic, ebic=ebic, delta_bic_vs_rtm=chi2_null - bic,
                    delta_ebic_vs_rtm=ebic_null - ebic, r2_projected=r2_p, n_fev=n_fev_tot,
                )

            ws = warm_starts or {}
            models["M1_Gain_Only"] = _fit_model(
                "M1_Gain_Only", ("gamma",),
                ws.get("M1_Gain_Only", [V9Parameters(eta=0, alpha=0, beta=0, gamma=g, rho=0.5) for g in (0.3, 1.0, 2.5)]),
            )
            p1 = models["M1_Gain_Only"].params
            models["M2_Fast_Tag"] = _fit_model(
                "M2_Fast_Tag", ("eta", "gamma"),
                ws.get("M2_Fast_Tag", [
                    p1.model_copy(update={"eta": 0.6}),
                    V9Parameters(eta=1.5, alpha=0, beta=0, gamma=0.5, rho=0.5),
                    V9Parameters(eta=2.5, alpha=0, beta=0, gamma=1.5, rho=0.5),
                ]),
            )
            p2 = models["M2_Fast_Tag"].params
            models["M3_STC_Core"] = _fit_model(
                "M3_STC_Core", ("eta", "alpha", "gamma"),
                ws.get("M3_STC_Core", [
                    p2.model_copy(update={"alpha": 1.5}),
                    V9Parameters(eta=1.0, alpha=2.5, beta=0, gamma=0.6, rho=0.5),
                    V9Parameters(eta=2.0, alpha=5.0, beta=0, gamma=1.5, rho=0.5),
                ]),
            )
            p3 = models["M3_STC_Core"].params
            models["M_Lin2R"] = _fit_model(
                "M_Lin2R", ("eta", "alpha", "gamma"),
                ws.get("M_Lin2R", [
                    V9Parameters(eta=0.5, alpha=1.0, beta=0, gamma=0.5, rho=0.5),
                    V9Parameters(eta=1.5, alpha=3.0, beta=0, gamma=1.0, rho=0.5),
                    V9Parameters(eta=2.5, alpha=6.0, beta=0, gamma=2.0, rho=0.5),
                ]),
                is_lin2r=True,
            )
            if fit_m4_m5:
                models["M4_Unified_Sym_STC"] = _fit_model(
                    "M4_Unified_Sym_STC", ("eta", "alpha", "beta", "gamma"),
                    ws.get("M4_Unified_Sym_STC", [
                        p3.model_copy(update={"beta": 0.4}),
                        p3.model_copy(update={"beta": 1.2}),
                    ]),
                )
                p4 = models["M4_Unified_Sym_STC"].params
                models["M5_Unified_Directed_STC"] = _fit_model(
                    "M5_Unified_Directed_STC", ("eta", "alpha", "beta", "gamma", "rho"),
                    ws.get("M5_Unified_Directed_STC", [
                        p4.model_copy(update={"rho": 0.2}),
                        p4.model_copy(update={"rho": 0.8}),
                    ]),
                )

            fitted_names = list(models.keys())
            winner_bic = min(fitted_names, key=lambda m: models[m].bic)
            winner_ebic = min(fitted_names, key=lambda m: models[m].ebic)

            lrt_pairs = [
                ("M1_vs_M0", "M0_RTM", "M1_Gain_Only", 1),
                ("M2_vs_M1", "M1_Gain_Only", "M2_Fast_Tag", 1),
                ("M3_vs_M2", "M2_Fast_Tag", "M3_STC_Core", 1),
                ("M3_vs_M0", "M0_RTM", "M3_STC_Core", 3),
            ]
            if fit_m4_m5:
                lrt_pairs += [
                    ("M4_vs_M3", "M3_STC_Core", "M4_Unified_Sym_STC", 1),
                    ("M5_vs_M4", "M4_Unified_Sym_STC", "M5_Unified_Directed_STC", 1),
                ]
            lrt_tests: dict[str, dict[str, float]] = {}
            for key, m_lo, m_hi, df in lrt_pairs:
                d_c2 = max(models[m_lo].chi2 - models[m_hi].chi2, 0.0)
                lrt_tests[key] = {
                    "delta_chi2": round(d_c2, 4),
                    "df": df,
                    "p_value": float(chi2_dist.sf(d_c2, df)),
                }

            boot_ci: dict[str, tuple[float, float]] = {}
            if run_bootstrap and all(sv is not None for sv in subj_vecs_by_coh):
                p_b = models["M3_STC_Core"].params
                y0 = eval_batch([p_b], is_lin2r=False)[0]
                names_3 = ("eta", "alpha", "gamma")
                h = 1.0e-3
                pts = [p_b.model_copy(update={nm: min(bounds_map[nm][1], getattr(p_b, nm) + h)}) for nm in names_3]
                fps = eval_batch(pts, is_lin2r=False)
                J3 = np.column_stack([(fps[j] - y0) / max(getattr(pts[j], names_3[j]) - getattr(p_b, names_3[j]), 1e-9) for j in range(3)])
                JtJ_inv = np.linalg.pinv(J3.T @ J3 + 1.0e-6 * np.eye(3))
                P_mat = JtJ_inv @ J3.T
                x_hat = np.array([p_b.eta, p_b.alpha, p_b.gamma], dtype=np.float64)
                rng_b = np.random.default_rng(self.inv_cfg.bootstrap_seed + 17)
                draws = np.empty((self.inv_cfg.n_bootstrap, 3), dtype=np.float64)
                for b in range(self.inv_cfg.n_bootstrap):
                    parts = []
                    for sv in subj_vecs_by_coh:
                        idx_b = rng_b.integers(0, sv.shape[0], size=sv.shape[0])
                        parts.append(sv[idx_b].mean(axis=0))
                    yb = np.concatenate(parts)
                    xb = x_hat + P_mat @ (yb - y_obs)
                    xb = np.clip(xb, [0.0, 0.0, 0.0], [self.inv_cfg.eta_max, self.inv_cfg.alpha_max, self.inv_cfg.gamma_max])
                    draws[b] = xb
                for j, nm in enumerate(names_3):
                    boot_ci[nm] = (round(float(np.percentile(draws[:, j], 2.5)), 4), round(float(np.percentile(draws[:, j], 97.5)), 4))

            return V9NestedInversionResult(
                winner_bic=winner_bic,
                winner_ebic=winner_ebic,
                best_params=models[winner_ebic].params,
                projected_noise_var=v_proj,
                bic_penalty_per_param=bic_pen,
                n_effective_scans=n_eff,
                models=models,
                lrt_tests=lrt_tests,
                bootstrap_ci_95=boot_ci,
                channel_scale_diagnostics=ctx["scale_diags"],
                redistribution_diagnostics=[
                    {
                        "cohort_id": coh.cohort_id,
                        "unbiased_var_intra": round(rs["unbiased_var_intra"], 6),
                        "unbiased_var_cross": round(rs["unbiased_var_cross"], 6),
                        "se_intra": round(rs["se_intra"], 6),
                        "se_cross": round(rs["se_cross"], 6),
                    }
                    for coh, rs in zip(cohorts, ctx["red_stats_list"])
                ],
            )
        finally:
            if pool is not None:
                pool.shutdown(wait=True)


def _compress_grid_to_svd_manifold(
    cohorts: list[V9CohortObservation],
    raw_grid: dict[Any, list[tuple[list[np.ndarray], np.ndarray]]],
    eta_grid: np.ndarray,
    alp_grid: np.ndarray,
    gam_grid: np.ndarray,
) -> tuple[list[dict[str, Any]], float]:
    ne, na, ng = len(eta_grid), len(alp_grid), len(gam_grid)
    ref_entry = raw_grid[(0, 0, 1)]
    zero_entry = [([np.zeros_like(b) for b in blks], np.zeros(2, dtype=np.float64)) for blks, _ in ref_entry]
    cohort_models: list[dict[str, Any]] = []
    max_svd_err = 0.0

    for ci, coh in enumerate(cohorts):
        n_blks = len(ref_entry[ci][0])
        blk_models = []
        for bi in range(n_blks):
            dim_b = ref_entry[ci][0][bi].shape[0]
            mat = np.zeros((ne * na * ng, dim_b), dtype=np.float64)
            idx_f = 0
            for ie in range(ne):
                for ia in range(na):
                    for ig in range(ng):
                        if ie == 0 and ig == 0:
                            vec = zero_entry[ci][0][bi]
                        elif ie == 0:
                            vec = raw_grid[(0, 0, ig)][ci][0][bi]
                        else:
                            vec = raw_grid[(ie, ia, ig)][ci][0][bi]
                        mat[idx_f] = vec
                        idx_f += 1
            U, s, Vt = np.linalg.svd(mat, full_matrices=False)
            if s[0] > 1.0e-12:
                r = int(max(1, np.sum(s > 1.0e-9 * s[0])))
                Q = Vt[:r].T.copy()
                coords_flat = U[:, :r] * s[:r][None, :]
                rel_e = float(np.sqrt(np.sum(s[r:] ** 2)) / max(np.sqrt(np.sum(s**2)), 1.0e-12)) if r < len(s) else 0.0
                max_svd_err = max(max_svd_err, rel_e)
            else:
                Q = np.zeros((dim_b, 1), dtype=np.float64)
                coords_flat = np.zeros((ne * na * ng, 1), dtype=np.float64)
            interp = RegularGridInterpolator(
                (eta_grid, alp_grid, gam_grid),
                coords_flat.reshape(ne, na, ng, -1),
                method="linear",
                bounds_error=False,
                fill_value=None,
            )
            blk_models.append({"Q": Q, "coords_flat": coords_flat, "interp": interp, "channel_idx": bi % 3})

        red_flat = np.zeros((ne * na * ng, 2), dtype=np.float64)
        idx_f = 0
        for ie in range(ne):
            for ia in range(na):
                for ig in range(ng):
                    if ie == 0 and ig == 0:
                        rv = zero_entry[ci][1]
                    elif ie == 0:
                        rv = raw_grid[(0, 0, ig)][ci][1]
                    else:
                        rv = raw_grid[(ie, ia, ig)][ci][1]
                    red_flat[idx_f] = rv
                    idx_f += 1
        red_interp = RegularGridInterpolator(
            (eta_grid, alp_grid, gam_grid),
            red_flat.reshape(ne, na, ng, 2),
            method="linear",
            bounds_error=False,
            fill_value=None,
        )
        cohort_models.append({"cohort_id": coh.cohort_id, "blocks": blk_models, "red_flat": red_flat, "red_interp": red_interp})

    return cohort_models, max_svd_err


_PERM_POOL: dict[str, Any] = {}


def _init_perm_worker(payload_path: str) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    with open(payload_path, "rb") as fh:
        payload = pickle.load(fh)
    _PERM_POOL.clear()
    _PERM_POOL.update(payload)
    _PERM_POOL["inverter"] = V9NestedInverter(
        V9OperatorConfig(**payload["op_cfg_dict"]),
        V9InversionConfig(**payload["inv_cfg_dict"]),
        max_doubling_iters=24,
        tol=1.0e-10,
    )


def _run_single_perm_worker(task: tuple[int, int]) -> tuple[float, float, float]:
    b_idx, perm_seed = task
    rng = np.random.default_rng(perm_seed)
    unique_clusters = _PERM_POOL["unique_clusters"]
    signs = rng.choice([-1.0, 1.0], size=len(unique_clusters))
    smap = dict(zip(unique_clusters, signs))

    obs_sub: list[V9CohortObservation] = _PERM_POOL["obs_sub"]
    frz_sub: list[V9Trajectory] = _PERM_POOL["frz_sub"]
    ckeys_list: list[list[tuple[str, str]]] = _PERM_POOL["ckeys_list"]
    sfc_corr_list: list[np.ndarray] = _PERM_POOL["sfc_corr_list"]

    perm_cohs: list[V9CohortObservation] = []
    for coh, frz, ckeys, sfc_base in zip(obs_sub, frz_sub, ckeys_list, sfc_corr_list):
        ev = np.asarray(coh.eval_indices, dtype=int)
        pre = np.asarray(coh.pre_indices, dtype=int)
        sfc = sfc_base.copy()
        sal = coh.subject_alff_obs.copy()
        sas = coh.subject_fc_lag_asym_obs.copy()
        frz_dfc = frz.FC0[ev] - frz.FC0[pre].mean(axis=0, keepdims=True)
        frz_la = np.log(np.maximum(frz.ALFF, 1.0e-12))
        frz_dal = frz_la[ev] - frz_la[pre].mean(axis=0, keepdims=True)
        frz_das = frz.FC_lag_asym[ev] - frz.FC_lag_asym[pre].mean(axis=0, keepdims=True)
        for s in range(sfc.shape[0]):
            if smap[ckeys[s]] > 0.0:
                continue
            p_fc = sfc[s, pre].mean(axis=0, keepdims=True)
            p_la = np.log(np.maximum(sal[s, pre], 1.0e-12)).mean(axis=0, keepdims=True)
            p_as = sas[s, pre].mean(axis=0, keepdims=True)
            sfc[s, ev] = np.clip(p_fc + frz_dfc - ((sfc[s, ev] - p_fc) - frz_dfc), -1.0, 1.0)
            sal[s, ev] = np.exp(p_la + frz_dal - ((np.log(np.maximum(sal[s, ev], 1.0e-12)) - p_la) - frz_dal))
            sas[s, ev] = p_as + frz_das - ((sas[s, ev] - p_as) - frz_das)
        perm_cohs.append(
            V9CohortObservation(
                cohort_id=coh.cohort_id, baseline=coh.baseline, segments=coh.segments,
                eval_indices=coh.eval_indices, pre_indices=coh.pre_indices,
                fc0_obs=sfc.mean(axis=0), alff_obs=sal.mean(axis=0), fc_lag_asym_obs=sas.mean(axis=0),
                obs_u_ext=coh.obs_u_ext, has_active_obs_drive=coh.has_active_obs_drive,
                subject_fc0_obs=sfc, subject_alff_obs=sal, subject_fc_lag_asym_obs=sas,
                subject_fc0_rtm_pred=None, fc0_rtm_pred=None,
                target_nodes=coh.target_nodes, tr_sec=coh.tr_sec,
                n_effective_scans=coh.n_effective_scans, channel_weights=coh.channel_weights,
                baseline_difference=coh.baseline_difference,
            )
        )

    inv: V9NestedInverter = _PERM_POOL["inverter"]
    ctx = inv.prepare_context(perm_cohs, reuse_frozen_trajs=frz_sub)
    y_obs = ctx["y_obs"]
    n_eff = int(sum(max(int(c.n_effective_scans), 1) for c in perm_cohs))
    bic_pen = max(math.log(max(n_eff, 2)), float(inv.inv_cfg.bic_min_penalty_per_param))

    basis_sub = _PERM_POOL["basis_sub"]
    B_cols = []
    for bk in range(6):
        parts = []
        for li in range(len(perm_cohs)):
            blks, red = basis_sub[bk][li]
            sc = ctx["scales_list"][li]
            cw = perm_cohs[li].channel_weights
            rs = ctx["red_stats_list"][li]
            rl = ctx["red_lev_list"][li]
            p_blks = [blks[bi].astype(np.float64) / sc[bi % 3] * cw[bi % 3] for bi in range(len(blks))]
            r_v = np.array([
                rl * cw[3] * (float(red[0]) / max(rs["se_intra"], 1e-6)),
                rl * cw[3] * (float(red[1]) / max(rs["se_cross"], 1e-6)),
            ], dtype=np.float64)
            parts.append(np.concatenate(p_blks + [r_v]))
        B_cols.append(np.concatenate(parts))
    B_mat = np.column_stack(B_cols)
    U_raw, s_raw, _ = np.linalg.svd(B_mat, full_matrices=False)
    keep_r = min(max(5, int(np.sum(s_raw > 1.0e-6 * max(s_raw[0], 1.0e-12)))), U_raw.shape[1], 6)
    U_pool = U_raw[:, :keep_r]
    v_proj, _ = _compute_projected_noise_var(perm_cohs, ctx, U_pool, inv.inv_cfg.bootstrap_seed)

    rss_null = float(np.sum(y_obs**2))
    chi2_null = rss_null / v_proj
    ebic_null = compute_chen_chen_ebic(chi2_null, 0, bic_pen)
    pts = _PERM_POOL["grid_pts_3d"]
    e_max, a_max, g_max = inv.inv_cfg.eta_max, inv.inv_cfg.alpha_max, inv.inv_cfg.gamma_max

    def _solve_fam(mlist: list[dict[str, Any]], specs: list[tuple[str, int, str]]) -> dict[str, float]:
        proj_blocks = []
        grid_rss = np.full(len(pts), rss_null, dtype=np.float64)
        for li, cm in enumerate(mlist):
            sl = ctx["coh_slices"][li]
            y_c = y_obs[sl]
            sc = ctx["scales_list"][li]
            cw = perm_cohs[li].channel_weights
            rs = ctx["red_stats_list"][li]
            rl = ctx["red_lev_list"][li]
            pos = 0
            for bm in cm["blocks"]:
                Q = bm["Q"]
                dim_b = Q.shape[0]
                y_b = y_c[pos : pos + dim_b]
                pos += dim_b
                ci_ch = bm["channel_idx"]
                sf = cw[ci_ch] / sc[ci_ch]
                qy = Q.T @ y_b
                cf = bm["coords_flat"] * sf
                grid_rss += np.sum(cf**2, axis=1) - 2.0 * (cf @ qy)
                proj_blocks.append((bm["interp"], sf, qy))
            y_red = y_c[-2:]
            r_sc = np.array([rl * cw[3] / max(rs["se_intra"], 1e-6), rl * cw[3] / max(rs["se_cross"], 1e-6)])
            rf = cm["red_flat"] * r_sc[None, :]
            grid_rss += np.sum(rf**2, axis=1) - 2.0 * (rf @ y_red)
            proj_blocks.append((cm["red_interp"], r_sc, y_red))

        def rss_pt(e: float, a: float, g: float) -> float:
            pt = np.array([[e, a, g]], dtype=np.float64)
            val = rss_null
            for interp, sf, qy in proj_blocks:
                c = interp(pt)[0] * sf
                val += float(np.dot(c, c) - 2.0 * np.dot(c, qy))
            return val

        out_eb: dict[str, float] = {}
        for mname, kp, kind in specs:
            if kind == "M2":
                cand = np.flatnonzero(pts[:, 1] == 0.0)
                top_c = cand[np.argsort(grid_rss[cand])[:2]]
                rb = rss_null
                for bi in top_c:
                    bi = int(bi)
                    rb = min(rb, float(grid_rss[bi]))
                    res = minimize(lambda z: rss_pt(float(z[0]), 0.0, float(z[1])), np.array([pts[bi, 0], pts[bi, 2]]), method="Powell", bounds=[(0.0, e_max), (0.0, g_max)], options={"xtol": 1e-3, "ftol": 1e-3})
                    rb = min(rb, float(res.fun))
            else:
                top_c = np.argsort(grid_rss)[:3]
                rb = rss_null
                for bi in top_c:
                    bi = int(bi)
                    rb = min(rb, float(grid_rss[bi]))
                    res = minimize(lambda z: rss_pt(float(z[0]), float(z[1]), float(z[2])), pts[bi].copy(), method="Powell", bounds=[(0.0, e_max), (0.0, a_max), (0.0, g_max)], options={"xtol": 1e-3, "ftol": 1e-3})
                    rb = min(rb, float(res.fun))
            out_eb[mname] = compute_chen_chen_ebic(rb / v_proj, kp, bic_pen)
        return out_eb

    eb_stc = _solve_fam(_PERM_POOL["stc_sub"], [("M2_Fast_Tag", 2, "M2"), ("M3_STC_Core", 3, "M3")])
    eb_lin = _solve_fam(_PERM_POOL["lin_sub"], [("M_Lin2R", 3, "M3")])
    return (
        ebic_null - eb_stc["M3_STC_Core"],
        eb_stc["M2_Fast_Tag"] - eb_stc["M3_STC_Core"],
        eb_lin["M_Lin2R"] - eb_stc["M3_STC_Core"],
    )


class V9FastManifoldEngine:

    def __init__(
        self,
        cohorts: list[V9CohortObservation],
        op_cfg: V9OperatorConfig,
        inv_cfg: V9InversionConfig | None = None,
        max_doubling_iters: int = 24,
        tol: float = 1.0e-10,
        verbose: bool = True,
        include_lin2r: bool = True,
    ) -> None:
        self.cohorts = cohorts
        self.op_cfg = op_cfg
        self.inv_cfg = inv_cfg or V9InversionConfig(n_workers=12)
        self.include_lin2r = bool(include_lin2r)
        self.inverter = V9NestedInverter(op_cfg, self.inv_cfg, max_doubling_iters=max_doubling_iters, tol=tol)
        self.ctx_full = self.inverter.prepare_context(cohorts)
        self.eta_grid = V9_ETA_GRID.copy()
        self.alp_grid = V9_ALP_GRID.copy()
        self.gam_grid = V9_GAM_GRID.copy()
        self.grid_pts_3d = np.array(
            [(e, a, g) for e in self.eta_grid for a in self.alp_grid for g in self.gam_grid],
            dtype=np.float64,
        )
        self._build_manifolds(verbose=verbose)

    def _build_manifolds(self, verbose: bool = True) -> None:
        t0 = time.perf_counter()
        ne, na, ng = len(self.eta_grid), len(self.alp_grid), len(self.gam_grid)
        stc_tasks: list[tuple[Any, dict[str, Any], bool]] = []
        lin_tasks: list[tuple[Any, dict[str, Any], bool]] = []

        for ie, ev in enumerate(self.eta_grid):
            for ig, gv in enumerate(self.gam_grid):
                if ie == 0 and ig == 0:
                    continue
                a_indices = [0] if ie == 0 else list(range(na))
                for ia in a_indices:
                    pd = {"eta": float(ev), "alpha": float(self.alp_grid[ia]), "beta": 0.0, "gamma": float(gv), "rho": 0.5}
                    stc_tasks.append(((ie, ia, ig), pd, False))
                    if self.include_lin2r:
                        lin_tasks.append(((ie, ia, ig), pd, True))

        basis_specs = [
            ("b0", {"eta": 0.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.8, "rho": 0.5}),
            ("b1", {"eta": 1.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.0, "rho": 0.5}),
            ("b2", {"eta": 1.0, "alpha": 2.2, "beta": 0.0, "gamma": 0.0, "rho": 0.5}),
            ("b3", {"eta": 1.0, "alpha": 2.2, "beta": 0.9, "gamma": 0.8, "rho": 0.1}),
            ("b4", {"eta": 1.0, "alpha": 2.2, "beta": 0.9, "gamma": 0.8, "rho": 0.9}),
            ("b5", {"eta": 1.0, "alpha": 2.2, "beta": 0.9, "gamma": 0.8, "rho": 0.5}),
        ]
        for bk, bp in basis_specs:
            stc_tasks.append((bk, bp, False))

        n_w = max(int(self.inv_cfg.n_workers), 1)
        payload = self.inverter._build_worker_payload(self.cohorts, self.ctx_full)
        if verbose:
            print(f"[V9 Manifold] Solving {len(stc_tasks)} STC + {len(lin_tasks)} M_Lin2R exact-ODE points across {len(self.cohorts)} arms ({n_w} workers)...", flush=True)

        raw_stc: dict[Any, list[tuple[list[np.ndarray], np.ndarray]]] = {}
        raw_lin: dict[Any, list[tuple[list[np.ndarray], np.ndarray]]] = {}

        if n_w > 1:
            with ProcessPoolExecutor(max_workers=n_w, initializer=_init_v9_worker, initargs=(payload,)) as ex:
                futs_s = {ex.submit(_eval_manifold_grid_task, tk): "stc" for tk in stc_tasks}
                futs_l = {ex.submit(_eval_manifold_grid_task, tk): "lin" for tk in lin_tasks}
                all_futs = {**futs_s, **futs_l}
                done = 0
                tot = len(all_futs)
                for fut in as_completed(all_futs):
                    kind = all_futs[fut]
                    k, val = fut.result()
                    if kind == "stc":
                        raw_stc[k] = val
                    else:
                        raw_lin[k] = val
                    done += 1
                    if verbose and (done % 60 == 0 or done == tot):
                        print(f"  [V9 Manifold] {done}/{tot} done ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            _init_v9_worker(payload)
            for tk in stc_tasks:
                k, val = _eval_manifold_grid_task(tk)
                raw_stc[k] = val
            for tk in lin_tasks:
                k, val = _eval_manifold_grid_task(tk)
                raw_lin[k] = val

        self.stc_models, self.stc_svd_err = _compress_grid_to_svd_manifold(
            self.cohorts, raw_stc, self.eta_grid, self.alp_grid, self.gam_grid
        )
        if self.include_lin2r:
            self.lin_models, self.lin_svd_err = _compress_grid_to_svd_manifold(
                self.cohorts, raw_lin, self.eta_grid, self.alp_grid, self.gam_grid
            )
        else:
            self.lin_models, self.lin_svd_err = None, 0.0
        self.basis_raw = [raw_stc[f"b{k}"] for k in range(6)]
        self.build_elapsed_sec = round(time.perf_counter() - t0, 2)
        if verbose:
            print(
                f"[V9 Manifold] Built in {self.build_elapsed_sec}s "
                f"(STC SVD err={self.stc_svd_err:.2e}, Lin2R SVD err={self.lin_svd_err:.2e})",
                flush=True,
            )

    def _fit_subset_from_obs(
        self,
        sub_indices: list[int],
        obs_cohorts: list[V9CohortObservation],
    ) -> dict[str, Any]:
        frz_sub = [self.ctx_full["frozen_trajs"][i] for i in sub_indices]
        ctx = self.inverter.prepare_context(obs_cohorts, reuse_frozen_trajs=frz_sub)
        y_obs = ctx["y_obs"]
        n_eff = int(sum(max(int(c.n_effective_scans), 1) for c in obs_cohorts))
        bic_pen = max(math.log(max(n_eff, 2)), float(self.inv_cfg.bic_min_penalty_per_param))

        B_cols = []
        for bk in range(6):
            parts = []
            for li, gi in enumerate(sub_indices):
                blks, red = self.basis_raw[bk][gi]
                sc = ctx["scales_list"][li]
                cw = obs_cohorts[li].channel_weights
                rs = ctx["red_stats_list"][li]
                rl = ctx["red_lev_list"][li]
                p_blks = [blks[bi].astype(np.float64) / sc[bi % 3] * cw[bi % 3] for bi in range(len(blks))]
                r_v = np.array([
                    rl * cw[3] * (float(red[0]) / max(rs["se_intra"], 1e-6)),
                    rl * cw[3] * (float(red[1]) / max(rs["se_cross"], 1e-6)),
                ], dtype=np.float64)
                parts.append(np.concatenate(p_blks + [r_v]))
            B_cols.append(np.concatenate(parts))
        B_mat = np.column_stack(B_cols)
        U_raw, s_raw, _ = np.linalg.svd(B_mat, full_matrices=False)
        keep_r = min(max(5, int(np.sum(s_raw > 1.0e-6 * max(s_raw[0], 1.0e-12)))), U_raw.shape[1], 6)
        U_pool = U_raw[:, :keep_r]
        v_proj, _ = _compute_projected_noise_var(obs_cohorts, ctx, U_pool, self.inv_cfg.bootstrap_seed)

        rss_null = float(np.sum(y_obs**2))
        chi2_null = rss_null / v_proj
        ebic_null = compute_chen_chen_ebic(chi2_null, 0, bic_pen)

        def _solve_manifold_family(model_list: list[dict[str, Any]], mode_specs: list[tuple[str, int, str]]) -> dict[str, dict[str, Any]]:
            proj_blocks = []
            grid_rss = np.full(len(self.grid_pts_3d), rss_null, dtype=np.float64)

            for li, gi in enumerate(sub_indices):
                cm = model_list[gi]
                sl = ctx["coh_slices"][li]
                y_c = y_obs[sl]
                sc = ctx["scales_list"][li]
                cw = obs_cohorts[li].channel_weights
                rs = ctx["red_stats_list"][li]
                rl = ctx["red_lev_list"][li]

                pos = 0
                for bm in cm["blocks"]:
                    Q = bm["Q"]
                    dim_b = Q.shape[0]
                    y_b = y_c[pos : pos + dim_b]
                    pos += dim_b
                    ci_ch = bm["channel_idx"]
                    scale_f = cw[ci_ch] / sc[ci_ch]
                    qy = Q.T @ y_b
                    cf = bm["coords_flat"] * scale_f
                    grid_rss += np.sum(cf**2, axis=1) - 2.0 * (cf @ qy)
                    proj_blocks.append((bm["interp"], scale_f, qy))

                y_red = y_c[-2:]
                red_scale = np.array([rl * cw[3] / max(rs["se_intra"], 1e-6), rl * cw[3] / max(rs["se_cross"], 1e-6)])
                rf = cm["red_flat"] * red_scale[None, :]
                grid_rss += np.sum(rf**2, axis=1) - 2.0 * (rf @ y_red)
                proj_blocks.append((cm["red_interp"], red_scale, y_red))

            def rss_at_pt(e: float, a: float, g: float) -> float:
                pt = np.array([[e, a, g]], dtype=np.float64)
                val = rss_null
                for interp, sf, qy in proj_blocks:
                    c = interp(pt)[0] * sf
                    val += float(np.dot(c, c) - 2.0 * np.dot(c, qy))
                return val

            out_f: dict[str, dict[str, Any]] = {}
            pts = self.grid_pts_3d
            for mname, k_p, kind in mode_specs:
                if kind == "M1":
                    mask = (pts[:, 0] == 0.0) & (pts[:, 1] == 0.0)
                    cand_i = np.flatnonzero(mask)
                    best_i = int(cand_i[np.argmin(grid_rss[cand_i])])
                    bg_p = V9Parameters(eta=0.0, alpha=0.0, beta=0.0, gamma=float(pts[best_i, 2]), rho=0.5)
                    x0 = np.array([pts[best_i, 2]])
                    res = minimize(lambda z: rss_at_pt(0.0, 0.0, float(z[0])), x0, method="Powell", bounds=[(0.0, self.inv_cfg.gamma_max)], options={"xtol": 1e-3, "ftol": 1e-3})
                    e_b, a_b, g_b = 0.0, 0.0, float(np.clip(res.x[0], 0.0, self.inv_cfg.gamma_max))
                    r_b = min(float(res.fun), float(grid_rss[best_i]), rss_null)
                    if r_b == float(grid_rss[best_i]):
                        e_b, a_b, g_b = 0.0, 0.0, float(pts[best_i, 2])
                elif kind == "M2":
                    mask = pts[:, 1] == 0.0
                    cand_i = np.flatnonzero(mask)
                    top_c = cand_i[np.argsort(grid_rss[cand_i])[:2]]
                    bi0 = int(top_c[0])
                    bg_p = V9Parameters(eta=float(pts[bi0, 0]), alpha=0.0, beta=0.0, gamma=float(pts[bi0, 2]), rho=0.5)
                    r_b, e_b, a_b, g_b = rss_null, 0.0, 0.0, 0.0
                    for bi in top_c:
                        bi = int(bi)
                        if float(grid_rss[bi]) < r_b:
                            r_b, e_b, a_b, g_b = float(grid_rss[bi]), float(pts[bi, 0]), 0.0, float(pts[bi, 2])
                        res = minimize(lambda z: rss_at_pt(float(z[0]), 0.0, float(z[1])), np.array([pts[bi, 0], pts[bi, 2]]), method="Powell", bounds=[(0.0, self.inv_cfg.eta_max), (0.0, self.inv_cfg.gamma_max)], options={"xtol": 1e-3, "ftol": 1e-3})
                        if float(res.fun) < r_b:
                            r_b = float(res.fun)
                            e_b, a_b, g_b = float(np.clip(res.x[0], 0.0, self.inv_cfg.eta_max)), 0.0, float(np.clip(res.x[1], 0.0, self.inv_cfg.gamma_max))
                else:
                    top_c = np.argsort(grid_rss)[:3]
                    bi0 = int(top_c[0])
                    bg_p = V9Parameters(eta=float(pts[bi0, 0]), alpha=float(pts[bi0, 1]), beta=0.0, gamma=float(pts[bi0, 2]), rho=0.5)
                    r_b, e_b, a_b, g_b = rss_null, 0.0, 0.0, 0.0
                    for bi in top_c:
                        bi = int(bi)
                        if float(grid_rss[bi]) < r_b:
                            r_b, e_b, a_b, g_b = float(grid_rss[bi]), float(pts[bi, 0]), float(pts[bi, 1]), float(pts[bi, 2])
                        res = minimize(lambda z: rss_at_pt(float(z[0]), float(z[1]), float(z[2])), pts[bi].copy(), method="Powell", bounds=[(0.0, self.inv_cfg.eta_max), (0.0, self.inv_cfg.alpha_max), (0.0, self.inv_cfg.gamma_max)], options={"xtol": 1e-3, "ftol": 1e-3})
                        if float(res.fun) < r_b:
                            r_b = float(res.fun)
                            e_b = float(np.clip(res.x[0], 0.0, self.inv_cfg.eta_max))
                            a_b = float(np.clip(res.x[1], 0.0, self.inv_cfg.alpha_max))
                            g_b = float(np.clip(res.x[2], 0.0, self.inv_cfg.gamma_max))
                c2 = r_b / v_proj
                eb = compute_chen_chen_ebic(c2, k_p, bic_pen)
                out_f[mname] = {
                    "k": k_p,
                    "params": V9Parameters(eta=e_b, alpha=a_b, beta=0.0, gamma=g_b, rho=0.5),
                    "best_grid_params": bg_p,
                    "rss": r_b,
                    "chi2": c2,
                    "ebic": eb,
                    "delta_chi2_vs_rtm": chi2_null - c2,
                    "delta_ebic_vs_rtm": ebic_null - eb,
                }
            return out_f

        stc_fits = _solve_manifold_family(
            self.stc_models,
            [("M1_Gain_Only", 1, "M1"), ("M2_Fast_Tag", 2, "M2"), ("M3_STC_Core", 3, "M3")],
        )
        lin_fits = (
            _solve_manifold_family(self.lin_models, [("M_Lin2R", 3, "M3")])
            if self.lin_models is not None
            else {}
        )
        all_m = {
            "M0_RTM": {"k": 0, "params": V9Parameters(eta=0, alpha=0, beta=0, gamma=0, rho=0.5), "rss": rss_null, "chi2": chi2_null, "ebic": ebic_null, "delta_chi2_vs_rtm": 0.0, "delta_ebic_vs_rtm": 0.0},
            **stc_fits,
            **lin_fits,
        }
        return {
            "v_proj": v_proj,
            "bic_pen": bic_pen,
            "n_eff": n_eff,
            "models": all_m,
            "winner_ebic": min(all_m.keys(), key=lambda m: all_m[m]["ebic"]),
            "d_ebic_m3_vs_rtm": all_m["M3_STC_Core"]["delta_ebic_vs_rtm"],
            "d_ebic_m3_vs_m2": all_m["M2_Fast_Tag"]["ebic"] - all_m["M3_STC_Core"]["ebic"],
            "d_ebic_m3_vs_lin2r": (all_m["M_Lin2R"]["ebic"] - all_m["M3_STC_Core"]["ebic"]) if "M_Lin2R" in all_m else 0.0,
        }

    def fit_subset_manifold_only(self, sub_indices: list[int]) -> dict[str, Any]:
        return self._fit_subset_from_obs(sub_indices, [self.cohorts[i] for i in sub_indices])

    def fit_subset_certified(self, sub_indices: list[int]) -> dict[str, Any]:
        obs_sub = [self.cohorts[i] for i in sub_indices]
        mf = self._fit_subset_from_obs(sub_indices, obs_sub)
        frz_sub = [self.ctx_full["frozen_trajs"][i] for i in sub_indices]
        ctx = self.inverter.prepare_context(obs_sub, reuse_frozen_trajs=frz_sub)
        y_obs = ctx["y_obs"]
        v_proj = mf["v_proj"]
        bic_pen = mf["bic_pen"]
        ebic_null = mf["models"]["M0_RTM"]["ebic"]
        chi2_null = mf["models"]["M0_RTM"]["chi2"]

        model_names = [m for m in ("M1_Gain_Only", "M2_Fast_Tag", "M3_STC_Core", "M_Lin2R") if m in mf["models"]]
        n_w = max(int(self.inv_cfg.n_workers), 1)
        payload = self.inverter._build_worker_payload(obs_sub, ctx)

        cands: list[tuple[str, V9Parameters, bool]] = []
        for mname in model_names:
            is_lin = mname == "M_Lin2R"
            p_pow = mf["models"][mname]["params"]
            cands.append((mname, p_pow, is_lin))
            p_bg = mf["models"][mname].get("best_grid_params")
            if p_bg is not None and p_bg.model_dump() != p_pow.model_dump():
                cands.append((mname, p_bg, is_lin))

        tasks: list[tuple[int, dict[str, Any], bool]] = []
        for _, p_obj, is_lin in cands:
            pd = p_obj.model_dump()
            for li in range(len(obs_sub)):
                tasks.append((li, pd, is_lin))

        if n_w > 1 and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=min(n_w, len(tasks)), initializer=_init_v9_worker, initargs=(payload,)) as ex:
                flat_vecs = list(ex.map(_eval_cohort_task, tasks))
        else:
            _init_v9_worker(payload)
            flat_vecs = [_eval_cohort_task(tk) for tk in tasks]

        certified: dict[str, Any] = {"M0_RTM": mf["models"]["M0_RTM"]}
        n_sub = len(obs_sub)
        for ci, (mname, p_obj, _) in enumerate(cands):
            y_pred = np.concatenate(flat_vecs[ci * n_sub : (ci + 1) * n_sub])
            rss_ex = float(np.sum((y_obs - y_pred) ** 2))
            c2_ex = rss_ex / v_proj
            k_p = int(mf["models"][mname]["k"])
            eb_ex = compute_chen_chen_ebic(c2_ex, k_p, bic_pen)
            if mname not in certified or c2_ex < certified[mname]["chi2"]:
                certified[mname] = {
                    "k": k_p,
                    "params": p_obj,
                    "rss": rss_ex,
                    "chi2": c2_ex,
                    "ebic": eb_ex,
                    "delta_chi2_vs_rtm": chi2_null - c2_ex,
                    "delta_ebic_vs_rtm": ebic_null - eb_ex,
                    "manifold_ebic_diff": abs(eb_ex - mf["models"][mname]["ebic"]),
                }

        nest_chain = ("M0_RTM", "M1_Gain_Only", "M2_Fast_Tag", "M3_STC_Core")
        for idx_n in range(1, len(nest_chain)):
            prev_m, curr_m = nest_chain[idx_n - 1], nest_chain[idx_n]
            if prev_m in certified and curr_m in certified and certified[prev_m]["chi2"] < certified[curr_m]["chi2"]:
                k_p = int(certified[curr_m]["k"])
                c2_ex = float(certified[prev_m]["chi2"])
                eb_ex = compute_chen_chen_ebic(c2_ex, k_p, bic_pen)
                certified[curr_m] = {
                    "k": k_p,
                    "params": certified[prev_m]["params"],
                    "rss": float(certified[prev_m]["rss"]),
                    "chi2": c2_ex,
                    "ebic": eb_ex,
                    "delta_chi2_vs_rtm": chi2_null - c2_ex,
                    "delta_ebic_vs_rtm": ebic_null - eb_ex,
                    "manifold_ebic_diff": abs(eb_ex - mf["models"][curr_m]["ebic"]),
                }

        return {
            "v_proj": v_proj,
            "bic_pen": bic_pen,
            "n_eff": mf["n_eff"],
            "models": certified,
            "winner_ebic": min(certified.keys(), key=lambda m: certified[m]["ebic"]),
            "d_ebic_m3_vs_rtm": certified["M3_STC_Core"]["delta_ebic_vs_rtm"],
            "d_ebic_m3_vs_m2": certified["M2_Fast_Tag"]["ebic"] - certified["M3_STC_Core"]["ebic"],
            "d_ebic_m3_vs_lin2r": (certified["M_Lin2R"]["ebic"] - certified["M3_STC_Core"]["ebic"]) if "M_Lin2R" in certified else 0.0,
        }

    def run_subject_cluster_permutations(
        self,
        sub_indices: list[int],
        n_perm: int = 250,
        seed: int = 202699,
        verbose: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        obs_sub = [self.cohorts[i] for i in sub_indices]
        frz_sub = [self.ctx_full["frozen_trajs"][i] for i in sub_indices]
        obs_cert = self.fit_subset_certified(sub_indices)

        ckeys_list = [c.get_cluster_keys() for c in obs_sub]
        unique_clusters = sorted(set(k for kl in ckeys_list for k in kl))
        sfc_corr_list = [c.get_rtm_corrected_fc0()[1] for c in obs_sub]

        light_obs = [
            V9CohortObservation(
                cohort_id=c.cohort_id, baseline=c.baseline, segments=c.segments,
                eval_indices=c.eval_indices, pre_indices=c.pre_indices,
                fc0_obs=c.fc0_obs, alff_obs=c.alff_obs, fc_lag_asym_obs=c.fc_lag_asym_obs,
                obs_u_ext=c.obs_u_ext, has_active_obs_drive=c.has_active_obs_drive,
                subject_fc0_obs=c.subject_fc0_obs, subject_alff_obs=c.subject_alff_obs,
                subject_fc_lag_asym_obs=c.subject_fc_lag_asym_obs,
                target_nodes=c.target_nodes, tr_sec=c.tr_sec,
                n_effective_scans=c.n_effective_scans, channel_weights=c.channel_weights,
                baseline_difference=c.baseline_difference,
            )
            for c in obs_sub
        ]
        payload = {
            "op_cfg_dict": self.op_cfg.model_dump(),
            "inv_cfg_dict": {
                "eta_max": self.inv_cfg.eta_max,
                "alpha_max": self.inv_cfg.alpha_max,
                "beta_max": self.inv_cfg.beta_max,
                "gamma_max": self.inv_cfg.gamma_max,
                "single_baseline_alff_floor": self.inv_cfg.single_baseline_alff_floor,
                "redistr_channel_weight": self.inv_cfg.redistr_channel_weight,
                "bic_min_penalty_per_param": self.inv_cfg.bic_min_penalty_per_param,
                "bootstrap_seed": self.inv_cfg.bootstrap_seed,
                "n_workers": 1,
            },
            "obs_sub": light_obs,
            "frz_sub": frz_sub,
            "ckeys_list": ckeys_list,
            "unique_clusters": unique_clusters,
            "sfc_corr_list": sfc_corr_list,
            "stc_sub": [self.stc_models[i] for i in sub_indices],
            "lin_sub": [self.lin_models[i] for i in sub_indices],
            "basis_sub": [[self.basis_raw[bk][i] for i in sub_indices] for bk in range(6)],
            "grid_pts_3d": self.grid_pts_3d,
        }
        tasks = [(b, int(seed) * 1009 + b * 97 + 13) for b in range(n_perm)]
        n_w = max(int(self.inv_cfg.n_workers), 1)
        if n_w > 1:
            tmp_dir = os.path.join("results", "v9_dev")
            os.makedirs(tmp_dir, exist_ok=True)
            fd, tmp_pkl = tempfile.mkstemp(prefix="_perm_payload_", suffix=".pkl", dir=tmp_dir)
            os.close(fd)
            try:
                with open(tmp_pkl, "wb") as fh:
                    pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
                with ProcessPoolExecutor(max_workers=n_w, initializer=_init_perm_worker, initargs=(tmp_pkl,)) as ex:
                    res_list = list(ex.map(_run_single_perm_worker, tasks))
            finally:
                if os.path.exists(tmp_pkl):
                    os.remove(tmp_pkl)
        else:
            fd, tmp_pkl = tempfile.mkstemp(prefix="_perm_payload_", suffix=".pkl")
            os.close(fd)
            try:
                with open(tmp_pkl, "wb") as fh:
                    pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
                _init_perm_worker(tmp_pkl)
                res_list = [_run_single_perm_worker(tk) for tk in tasks]
            finally:
                if os.path.exists(tmp_pkl):
                    os.remove(tmp_pkl)

        arr_res = np.asarray(res_list, dtype=np.float64)
        null_m3_vs_rtm = arr_res[:, 0]
        null_m3_vs_m2 = arr_res[:, 1]
        null_m3_vs_lin = arr_res[:, 2]

        p_vs_rtm = float((int(np.sum(null_m3_vs_rtm >= obs_cert["d_ebic_m3_vs_rtm"])) + 1) / (n_perm + 1))
        p_vs_m2 = float((int(np.sum(null_m3_vs_m2 >= obs_cert["d_ebic_m3_vs_m2"])) + 1) / (n_perm + 1))
        p_vs_lin = float((int(np.sum(null_m3_vs_lin >= obs_cert["d_ebic_m3_vs_lin2r"])) + 1) / (n_perm + 1))
        if verbose:
            print(
                f"  [Perm N={n_perm}, clusters={len(unique_clusters)}] "
                f"dEBIC(M3-RTM)={obs_cert['d_ebic_m3_vs_rtm']:+.2f} (p={p_vs_rtm:.4f}) | "
                f"dEBIC(M3-M2)={obs_cert['d_ebic_m3_vs_m2']:+.2f} (p={p_vs_m2:.4f}) | "
                f"dEBIC(M3-Lin2R)={obs_cert['d_ebic_m3_vs_lin2r']:+.2f} (p={p_vs_lin:.4f}) "
                f"({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        return {
            "n_perm": n_perm,
            "n_unique_clusters": len(unique_clusters),
            "observed_certified": {
                k: {
                    "k": v["k"],
                    "params": v["params"].model_dump(),
                    "chi2": round(v["chi2"], 4),
                    "ebic": round(v["ebic"], 4),
                    "delta_chi2_vs_rtm": round(v["delta_chi2_vs_rtm"], 4),
                    "delta_ebic_vs_rtm": round(v["delta_ebic_vs_rtm"], 4),
                }
                for k, v in obs_cert["models"].items()
            },
            "winner_ebic": obs_cert["winner_ebic"],
            "d_ebic_m3_vs_rtm": round(obs_cert["d_ebic_m3_vs_rtm"], 4),
            "d_ebic_m3_vs_m2": round(obs_cert["d_ebic_m3_vs_m2"], 4),
            "d_ebic_m3_vs_lin2r": round(obs_cert["d_ebic_m3_vs_lin2r"], 4),
            "perm_p_m3_vs_rtm": round(p_vs_rtm, 4),
            "perm_p_m3_vs_m2": round(p_vs_m2, 4),
            "perm_p_m3_vs_lin2r": round(p_vs_lin, 4),
            "null_p95_m3_vs_rtm": round(float(np.percentile(null_m3_vs_rtm, 95)), 3),
            "null_p95_m3_vs_m2": round(float(np.percentile(null_m3_vs_m2, 95)), 3),
            "null_p95_m3_vs_lin2r": round(float(np.percentile(null_m3_vs_lin, 95)), 3),
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
