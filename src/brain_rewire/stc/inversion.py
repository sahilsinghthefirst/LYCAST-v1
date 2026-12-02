from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist

from brain_rewire.data.adapters import MOUBaseline
from brain_rewire.stc.operator import (
    V8_NESTED_MODELS,
    V8MOUTrajectory,
    V8OperatorConfig,
    V8Parameters,
    V8SegmentSpec,
    V8TwoStageSTCOperator,
)


def _circuit_edge_masks(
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
        n_s = subject_fc0.shape[0]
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

        loo_intra = np.empty(n_s, dtype=np.float64)
        loo_cross = np.empty(n_s, dtype=np.float64)
        for s in range(n_s):
            keep = [k for k in range(n_s) if k != s]
            sub_k = dfc_sub_net[keep]
            mk = sub_k.mean(axis=0)
            ek = sub_k - mk[None, :]
            nk = len(keep)
            if nk >= 2:
                nv_i = float(np.sum(np.var(ek[:, intra_mask], axis=1)) / (nk * (nk - 1)))
                nv_c = float(np.sum(np.var(ek[:, cross_mask], axis=1)) / (nk * (nk - 1)))
            else:
                nv_i, nv_c = noise_var_intra, noise_var_cross
            loo_intra[s] = float(np.var(mk[intra_mask])) - nv_i
            loo_cross[s] = float(np.var(mk[cross_mask])) - nv_c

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
        "obs_rms_raw_intra": float(np.sqrt(max(raw_var_intra, 0.0))),
        "obs_rms_raw_cross": float(np.sqrt(max(raw_var_cross, 0.0))),
        "obs_rms_debiased_intra": float(np.sign(unbiased_intra) * np.sqrt(abs(unbiased_intra))),
        "obs_rms_debiased_cross": float(np.sign(unbiased_cross) * np.sqrt(abs(unbiased_cross))),
        "se_intra": se_intra,
        "se_cross": se_cross,
        "pseudo_intra": pseudo_intra,
        "pseudo_cross": pseudo_cross,
    }


@dataclass
class V8CohortObservation:

    cohort_id: str
    baseline: MOUBaseline
    segments: list[V8SegmentSpec]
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


@dataclass
class V8NestedModelFit:
    model_name: str
    k: int
    free_params: tuple[str, ...]
    params: V8Parameters
    rss: float
    chi2: float
    delta_chi2_vs_null: float
    bic: float
    ebic: float
    delta_bic_vs_null: float
    delta_ebic_vs_null: float
    r2_projected: float
    n_fev: int


@dataclass
class V8InversionConfig:
    eta_max: float = 4.0
    alpha_max: float = 12.0
    beta_max: float = 4.0
    gamma_max: float = 4.0
    lam_act_fixed: float = 0.0
    max_nfev_per_start: int = 30
    diff_step: float = 1.0e-3
    single_baseline_alff_floor: float = 0.05
    redistr_channel_weight: float = 1.0
    bic_min_penalty_per_param: float = 6.0
    ebic_gamma: float = 0.5
    min_active_param: float = 0.02
    n_bootstrap: int = 1000
    bootstrap_seed: int = 202681
    n_workers: int = 1


@dataclass
class V8NestedInversionResult:
    winner_bic: str
    winner_ebic: str
    best_params: V8Parameters
    full_directed_params: V8Parameters
    projected_noise_var: float
    bic_penalty_per_param: float
    ebic_penalty_per_param: float
    n_effective_scans: int
    models: dict[str, V8NestedModelFit]
    lrt_tests: dict[str, dict[str, float]]
    bootstrap_ci_95: dict[str, tuple[float, float]]
    bootstrap_support_freq: dict[str, float]
    jacobian_5param_svs: list[float]
    jacobian_5param_cond: float
    channel_scale_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    redistribution_diagnostics: list[dict[str, Any]] = field(default_factory=list)


_POOL_STATE: dict[str, Any] = {}


def _init_v8_pool_worker(payload: dict[str, Any]) -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _POOL_STATE.clear()
    _POOL_STATE.update(payload)
    _POOL_STATE["op"] = V8TwoStageSTCOperator(
        V8OperatorConfig(**payload["op_cfg_dict"]),
        max_doubling_iters=payload["max_doubling_iters"],
        tol=payload["tol"],
    )


def _eval_cohort_worker(task: tuple[int, dict[str, Any]]) -> np.ndarray:
    idx, p_dict = task
    c = _POOL_STATE["cohorts"][idx]
    op: V8TwoStageSTCOperator = _POOL_STATE["op"]
    c_len = _POOL_STATE["causal_lens"][idx]
    traj = op.rollout(
        c["baseline"],
        c["segments"][: c_len - 1],
        V8Parameters(**p_dict),
        obs_u_ext=None if c["obs_u_ext"] is None else c["obs_u_ext"][:c_len],
        sample_tr_sec=c["tr_sec"],
        lag_readout_indices=c["eval_set"],
    )
    return _extract_v8_delta_vector(
        traj.FC0, traj.ALFF, traj.FC_lag_asym,
        c["frz_fc0"], c["frz_alff"], c["frz_asym"],
        c["eval_indices"], c["scales"], c["channel_weights"], c["triu_idx"],
        c["intra_m"], c["cross_m"], c["r_se"], c["r_lev"],
        pre_indices=c["pre_indices"], baseline_difference=c["baseline_difference"],
    )


def calibrate_v8_cohort_channel_scales(
    cohort: V8CohortObservation,
    frozen_traj: V8MOUTrajectory,
    triu_idx: tuple[np.ndarray, np.ndarray],
    single_baseline_alff_floor: float = 0.05,
) -> tuple[tuple[float, float, float], dict[str, Any]]:
    pre = np.asarray(cohort.pre_indices, dtype=int)
    ev = np.asarray(cohort.eval_indices, dtype=int)
    mult = float(np.sqrt(max(len(ev), 1)))

    if len(pre) >= 1:
        r_fc0 = (cohort.fc0_obs[pre] - frozen_traj.FC0[pre])[:, triu_idx[0], triu_idx[1]]
        r_alff = np.log(np.maximum(cohort.alff_obs[pre], 1.0e-12)) - np.log(
            np.maximum(frozen_traj.ALFF[pre], 1.0e-12)
        )
        r_asym = (cohort.fc_lag_asym_obs[pre] - frozen_traj.FC_lag_asym[pre])[:, triu_idx[0], triu_idx[1]]
        pre_fc0 = float(np.sqrt(np.mean(r_fc0**2)))
        pre_alff = float(np.sqrt(np.mean(r_alff**2)))
        pre_asym = float(np.sqrt(np.mean(r_asym**2)))
    else:
        pre_fc0, pre_alff, pre_asym = 0.05, 0.08, 0.03

    sem_fc0 = sem_alff = sem_asym = 0.0
    n_subj = 0
    if cohort.subject_fc0_obs is not None and cohort.subject_fc0_obs.shape[0] >= 2:
        n_subj = int(cohort.subject_fc0_obs.shape[0])
        if cohort.baseline_difference and len(pre) > 0:
            s_fc0_arr = (
                cohort.subject_fc0_obs[:, ev].mean(axis=1) - cohort.subject_fc0_obs[:, pre].mean(axis=1)
            )[:, triu_idx[0], triu_idx[1]]
            log_a = np.log(np.maximum(cohort.subject_alff_obs, 1.0e-12))
            s_alff_arr = log_a[:, ev].mean(axis=1) - log_a[:, pre].mean(axis=1)
            s_asym_arr = (
                cohort.subject_fc_lag_asym_obs[:, ev].mean(axis=1)
                - cohort.subject_fc_lag_asym_obs[:, pre].mean(axis=1)
            )[:, triu_idx[0], triu_idx[1]]
        else:
            s_fc0_arr = cohort.subject_fc0_obs[:, ev].mean(axis=1)[:, triu_idx[0], triu_idx[1]]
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

    diag = {
        "cohort_id": cohort.cohort_id,
        "n_subjects": n_subj,
        "n_pre": int(len(pre)),
        "n_eval": int(len(ev)),
        "final_scales": [round(s_fc0, 5), round(s_alff, 5), round(s_asym, 5)],
        "has_active_obs_drive": cohort.has_active_obs_drive,
    }
    return (s_fc0, s_alff, s_asym), diag


def _extract_v8_delta_vector(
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
        w1 = np.sqrt(mid)
        w2 = np.sqrt(n_t - mid)
        return np.concatenate(
            [
                w1 * d_fc0[:mid].mean(axis=0),
                w1 * d_alff[:mid].mean(axis=0),
                w1 * d_asym[:mid].mean(axis=0),
                w2 * d_fc0[mid:].mean(axis=0),
                w2 * d_alff[mid:].mean(axis=0),
                w2 * d_asym[mid:].mean(axis=0),
                red_vec,
            ]
        )
    w_all = np.sqrt(max(n_t, 1))
    return np.concatenate(
        [w_all * d_fc0.mean(axis=0), w_all * d_alff.mean(axis=0), w_all * d_asym.mean(axis=0), red_vec]
    )


def _v8_pre_scan_residual_vectors(
    cohort: V8CohortObservation,
    frozen_traj: V8MOUTrajectory,
    scales: tuple[float, float, float],
    triu_idx: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    pre = np.asarray(cohort.pre_indices, dtype=int)
    s_fc0, s_alff, s_asym = scales
    c_fc0, c_alff, c_asym, _ = cohort.channel_weights
    use_two_bins = len(cohort.eval_indices) >= 4
    red_pad = np.zeros(2, dtype=np.float64)
    vecs: list[np.ndarray] = []

    if cohort.subject_fc0_obs is not None and cohort.subject_fc0_obs.shape[0] >= 2:
        ns = cohort.subject_fc0_obs.shape[0]
        inv_s = 1.0 / np.sqrt(ns)
        for s_idx in range(ns):
            for t in pre:
                v_fc0 = (cohort.subject_fc0_obs[s_idx, t] - frozen_traj.FC0[t])[triu_idx] / s_fc0 * c_fc0 * inv_s
                v_alff = (
                    np.log(np.maximum(cohort.subject_alff_obs[s_idx, t], 1.0e-12))
                    - np.log(np.maximum(frozen_traj.ALFF[t], 1.0e-12))
                ) / s_alff * c_alff * inv_s
                v_asym = (cohort.subject_fc_lag_asym_obs[s_idx, t] - frozen_traj.FC_lag_asym[t])[triu_idx] / s_asym * c_asym * inv_s
                base = np.concatenate([v_fc0, v_alff, v_asym])
                vecs.append(np.concatenate([base, base, red_pad]) if use_two_bins else np.concatenate([base, red_pad]))
    else:
        for t in pre:
            v_fc0 = (cohort.fc0_obs[t] - frozen_traj.FC0[t])[triu_idx] / s_fc0 * c_fc0
            v_alff = (
                np.log(np.maximum(cohort.alff_obs[t], 1.0e-12))
                - np.log(np.maximum(frozen_traj.ALFF[t], 1.0e-12))
            ) / s_alff * c_alff
            v_asym = (cohort.fc_lag_asym_obs[t] - frozen_traj.FC_lag_asym[t])[triu_idx] / s_asym * c_asym
            base = np.concatenate([v_fc0, v_alff, v_asym])
            vecs.append(np.concatenate([base, base, red_pad]) if use_two_bins else np.concatenate([base, red_pad]))
    return np.stack(vecs, axis=0) if vecs else np.zeros((0, 0), dtype=np.float64)


class V8NestedInverter:

    def __init__(
        self,
        op_config: V8OperatorConfig | None = None,
        inv_config: V8InversionConfig | None = None,
        max_doubling_iters: int = 24,
        tol: float = 1.0e-11,
    ) -> None:
        self.op_cfg = op_config or V8OperatorConfig()
        self.inv_cfg = inv_config or V8InversionConfig()
        self.max_doubling_iters = int(max_doubling_iters)
        self.tol = float(tol)
        self.op = V8TwoStageSTCOperator(self.op_cfg, max_doubling_iters=max_doubling_iters, tol=tol)

    def _null_params(self) -> V8Parameters:
        return V8Parameters(
            eta=0.0, alpha=0.0, beta=0.0, gamma=0.0, rho=0.5, lam_act=self.inv_cfg.lam_act_fixed
        )

    def _open_pool(
        self, cohorts: list[V8CohortObservation], ctx: dict[str, Any]
    ) -> ProcessPoolExecutor | None:
        if self.inv_cfg.n_workers <= 1:
            return None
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
        payload = {
            "op_cfg_dict": self.op_cfg.model_dump(),
            "max_doubling_iters": self.max_doubling_iters,
            "tol": self.tol,
            "cohorts": worker_cohs,
            "causal_lens": ctx["causal_lens"],
        }
        return ProcessPoolExecutor(
            max_workers=int(self.inv_cfg.n_workers),
            initializer=_init_v8_pool_worker,
            initargs=(payload,),
        )

    def _prepare_context(self, cohorts: list[V8CohortObservation]) -> dict[str, Any]:
        p_null = self._null_params()
        frozen_trajs, scales_list, triu_list, masks_list = [], [], [], []
        red_stats_list, red_lev_list, scale_diags = [], [], []
        y_parts, pre_res_by_cohort, causal_lens, eval_sets = [], [], [], []

        for coh in cohorts:
            n = coh.baseline.n_rois
            triu_idx = np.triu_indices(n, k=1)
            tr = coh.baseline.tr_sec if coh.tr_sec is None else coh.tr_sec
            c_len = max(max(coh.eval_indices), max(coh.pre_indices)) + 1
            ev_set = set(coh.pre_indices) | set(coh.eval_indices)
            causal_lens.append(c_len)
            eval_sets.append(ev_set)

            frz = self.op.rollout(
                coh.baseline,
                coh.segments[: c_len - 1],
                p_null,
                obs_u_ext=None if coh.obs_u_ext is None else coh.obs_u_ext[:c_len],
                sample_tr_sec=tr,
                lag_readout_indices=ev_set,
            )
            scales, sdiag = calibrate_v8_cohort_channel_scales(
                coh, frz, triu_idx, single_baseline_alff_floor=self.inv_cfg.single_baseline_alff_floor
            )
            intra_m, cross_m = _circuit_edge_masks(n, triu_idx, coh.get_active_nodes())
            rstat = compute_unbiased_redistribution_stats(
                coh.fc0_obs, coh.subject_fc0_obs, frz.FC0,
                coh.eval_indices, coh.pre_indices, triu_idx, intra_m, cross_m, coh.baseline_difference,
            )
            r_lev = float(np.sqrt(max(n / 2.0, 1.0)) * self.inv_cfg.redistr_channel_weight)
            r_se = (rstat["se_intra"], rstat["se_cross"])

            y_c = _extract_v8_delta_vector(
                coh.fc0_obs, coh.alff_obs, coh.fc_lag_asym_obs,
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
            pre_res_by_cohort.append(_v8_pre_scan_residual_vectors(coh, frz, scales, triu_idx))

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
        }

    def _make_batch_evaluator(
        self, ctx: dict[str, Any], pool: ProcessPoolExecutor | None
    ) -> Any:
        cohorts = ctx["cohorts"]
        n_coh = len(cohorts)
        y_dim = ctx["y_dim"]

        def eval_batch(params_list: list[V8Parameters]) -> list[np.ndarray]:
            if not params_list:
                return []
            if pool is None:
                out: list[np.ndarray] = []
                for params in params_list:
                    if params.is_null():
                        out.append(np.zeros(y_dim, dtype=np.float64))
                        continue
                    parts = []
                    for i, coh in enumerate(cohorts):
                        c_len = ctx["causal_lens"][i]
                        tr = coh.baseline.tr_sec if coh.tr_sec is None else coh.tr_sec
                        traj = self.op.rollout(
                            coh.baseline,
                            coh.segments[: c_len - 1],
                            params,
                            obs_u_ext=None if coh.obs_u_ext is None else coh.obs_u_ext[:c_len],
                            sample_tr_sec=tr,
                            lag_readout_indices=ctx["eval_sets"][i],
                        )
                        frz = ctx["frozen_trajs"][i]
                        rstat = ctx["red_stats_list"][i]
                        intra_m, cross_m = ctx["masks_list"][i]
                        parts.append(
                            _extract_v8_delta_vector(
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

            tasks: list[tuple[int, dict[str, Any]]] = []
            non_null_indices: list[int] = []
            for pi, params in enumerate(params_list):
                if params.is_null():
                    continue
                non_null_indices.append(pi)
                pd = params.model_dump()
                for ci in range(n_coh):
                    tasks.append((ci, pd))
            flat_results = list(pool.map(_eval_cohort_worker, tasks))
            out = [np.zeros(y_dim, dtype=np.float64) for _ in params_list]
            ptr = 0
            for pi in non_null_indices:
                out[pi] = np.concatenate(flat_results[ptr : ptr + n_coh])
                ptr += n_coh
            return out

        return eval_batch

    def compute_5param_jacobian(
        self,
        cohorts: list[V8CohortObservation],
        probe: V8Parameters | None = None,
        eps: float = 1.0e-3,
    ) -> tuple[np.ndarray, list[float], float]:
        ctx = self._prepare_context(cohorts)
        p = probe or V8Parameters(
            eta=1.0, alpha=2.2, beta=0.9, gamma=0.8, rho=0.5, lam_act=self.inv_cfg.lam_act_fixed
        )
        pool = self._open_pool(cohorts, ctx)
        try:
            eval_batch = self._make_batch_evaluator(ctx, pool)
            p_pairs, steps = [], []
            for nm, lo, hi in [
                ("eta", 0.0, self.inv_cfg.eta_max),
                ("alpha", 0.0, self.inv_cfg.alpha_max),
                ("beta", 0.0, self.inv_cfg.beta_max),
                ("gamma", 0.0, self.inv_cfg.gamma_max),
                ("rho", 0.0, 1.0),
            ]:
                val = float(getattr(p, nm))
                vp, vm = min(hi, val + eps), max(lo, val - eps)
                p_pairs.append(p.model_copy(update={nm: vp}))
                p_pairs.append(p.model_copy(update={nm: vm}))
                steps.append(max(vp - vm, 1.0e-9))
            vals = eval_batch(p_pairs)
            J = np.column_stack([(vals[2 * j] - vals[2 * j + 1]) / steps[j] for j in range(5)])
            svs = np.linalg.svd(J, compute_uv=False)
            cond = float(svs[0] / max(svs[-1], 1.0e-12)) if len(svs) else float("inf")
            return J, [round(float(s), 4) for s in svs], round(cond, 2)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    def invert(self, cohorts: list[V8CohortObservation], run_bootstrap: bool = True) -> V8NestedInversionResult:
        if not cohorts:
            raise ValueError("Must provide at least one V8CohortObservation.")

        ctx = self._prepare_context(cohorts)
        y_obs: np.ndarray = ctx["y_obs"]
        y_dim: int = ctx["y_dim"]
        pool = self._open_pool(cohorts, ctx)

        try:
            eval_batch = self._make_batch_evaluator(ctx, pool)

            p_probe = V8Parameters(
                eta=1.0, alpha=2.2, beta=0.9, gamma=0.8, rho=0.5, lam_act=self.inv_cfg.lam_act_fixed
            )
            basis_params = [
                p_probe.model_copy(update={"eta": 0.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.8}),
                p_probe.model_copy(update={"eta": 1.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.0, "rho": 0.5}),
                p_probe.model_copy(update={"eta": 1.0, "alpha": 2.2, "beta": 0.0, "gamma": 0.0, "rho": 0.5}),
                p_probe.model_copy(update={"eta": 1.0, "alpha": 2.2, "beta": 0.9, "gamma": 0.8, "rho": 0.1}),
                p_probe.model_copy(update={"eta": 1.0, "alpha": 2.2, "beta": 0.9, "gamma": 0.8, "rho": 0.9}),
                p_probe,
            ]
            B_mat = np.column_stack(eval_batch(basis_params))
            U_raw, s_raw, _ = np.linalg.svd(B_mat, full_matrices=False)
            keep_r = min(max(5, int(np.sum(s_raw > 1.0e-6 * max(s_raw[0], 1.0e-12)))), U_raw.shape[1], 6)
            U_pool = U_raw[:, :keep_r]
            d_pool = U_pool.shape[1]

            rng_noise = np.random.default_rng(self.inv_cfg.bootstrap_seed)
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
                            i1 = rng_noise.integers(0, arr.shape[0])
                            i2 = rng_noise.integers(0, arr.shape[0])
                            cl = (arr.shape[1] - 2) // 2
                            e_c = np.concatenate([arr[i1, :cl], arr[i2, cl : 2 * cl], arr[i1, -2:]])
                        else:
                            e_c = arr[rng_noise.integers(0, arr.shape[0])]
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
                if coh.subject_fc0_obs is not None and coh.subject_fc0_obs.shape[0] >= 2:
                    ns = coh.subject_fc0_obs.shape[0]
                    p_i, p_c = rstat["pseudo_intra"], rstat["pseudo_cross"]
                    sv = np.stack(
                        [
                            _extract_v8_delta_vector(
                                coh.subject_fc0_obs[s], coh.subject_alff_obs[s], coh.subject_fc_lag_asym_obs[s],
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

            if not has_pre_multi and not has_all_subj:
                coef, _, _, _ = np.linalg.lstsq(B_mat, y_obs, rcond=None)
                v_proj_pre = float(np.mean((y_obs - B_mat @ coef) ** 2))

            v_proj = max(v_proj_pre, v_proj_subj_sem if has_all_subj else 0.0, 1.0e-4)
            n_eff_scans = max(sum(max(int(c.n_effective_scans), 1) for c in cohorts), 10)
            bic_pen = max(self.inv_cfg.bic_min_penalty_per_param, float(np.log(n_eff_scans)))
            ebic_pen = float(bic_pen + 2.0 * self.inv_cfg.ebic_gamma * np.log(5.0))

            rss_null = float(np.dot(y_obs, y_obs))
            chi2_null = rss_null / v_proj
            y_proj_energy = float(np.dot(U_pool.T @ y_obs, U_pool.T @ y_obs))

            bounds_map = {
                "eta": (0.0, self.inv_cfg.eta_max),
                "alpha": (0.0, self.inv_cfg.alpha_max),
                "beta": (0.0, self.inv_cfg.beta_max),
                "gamma": (0.0, self.inv_cfg.gamma_max),
                "rho": (0.0, 1.0),
            }

            def _fit_nested(
                model_name: str,
                free_params: tuple[str, ...],
                starts: list[dict[str, float]],
                n_opt_starts: int = 1,
            ) -> V8NestedModelFit:
                k = len(free_params)
                if k == 0:
                    return V8NestedModelFit(
                        model_name=model_name, k=0, free_params=(), params=self._null_params(),
                        rss=rss_null, chi2=chi2_null, delta_chi2_vs_null=0.0,
                        bic=chi2_null, ebic=chi2_null, delta_bic_vs_null=0.0, delta_ebic_vs_null=0.0,
                        r2_projected=0.0, n_fev=0,
                    )

                lb = [bounds_map[pn][0] for pn in free_params]
                ub = [bounds_map[pn][1] for pn in free_params]

                def vec_to_params(x: np.ndarray) -> V8Parameters:
                    kw: dict[str, float] = {
                        "eta": 0.0, "alpha": 0.0, "beta": 0.0, "gamma": 0.0,
                        "rho": 0.5, "lam_act": self.inv_cfg.lam_act_fixed,
                    }
                    for pn, val in zip(free_params, x):
                        lo_p, hi_p = bounds_map[pn]
                        kw[pn] = float(np.clip(val, lo_p, hi_p))
                    return V8Parameters(**kw)

                x0_list = [
                    np.clip(np.array([float(st[pn]) for pn in free_params], dtype=np.float64), lb, ub)
                    for st in starts
                ]
                f0_list = eval_batch([vec_to_params(x0) for x0 in x0_list])
                scored = sorted(
                    [(float(np.dot(y_obs - f0, y_obs - f0)), x0) for x0, f0 in zip(x0_list, f0_list)],
                    key=lambda t: t[0],
                )

                best_rss = rss_null
                best_p = self._null_params()
                best_res_vec = y_obs.copy()
                total_fev = len(starts)
                cache_last: dict[str, Any] = {"x": None, "f": None}

                def resid_fn(x: np.ndarray) -> np.ndarray:
                    f = eval_batch([vec_to_params(x)])[0]
                    cache_last["x"] = x.copy()
                    cache_last["f"] = f
                    return f - y_obs

                def jac_fn(x: np.ndarray) -> np.ndarray:
                    if cache_last["x"] is not None and np.array_equal(cache_last["x"], x):
                        f_base = cache_last["f"]
                    else:
                        f_base = eval_batch([vec_to_params(x)])[0]
                    p_pert, h_list = [], []
                    for j in range(k):
                        h = self.inv_cfg.diff_step * max(1.0, abs(float(x[j])))
                        xp = x.copy()
                        if xp[j] + h <= ub[j]:
                            xp[j] += h
                            h_list.append(h)
                        else:
                            xp[j] -= h
                            h_list.append(-h)
                        p_pert.append(vec_to_params(xp))
                    f_pert = eval_batch(p_pert)
                    J_loc = np.empty((y_dim, k), dtype=np.float64)
                    for j in range(k):
                        J_loc[:, j] = (f_pert[j] - f_base) / h_list[j]
                    return J_loc

                for i_s in range(min(n_opt_starts, len(scored))):
                    sol = least_squares(
                        resid_fn, scored[i_s][1], jac=jac_fn, bounds=(lb, ub),
                        method="trf", x_scale="jac", ftol=1.0e-5, xtol=1.0e-4, gtol=1.0e-5,
                        max_nfev=self.inv_cfg.max_nfev_per_start,
                    )
                    total_fev += int(sol.nfev)
                    rss_c = float(np.dot(sol.fun, sol.fun))
                    if rss_c < best_rss:
                        best_rss = rss_c
                        best_p = vec_to_params(sol.x)
                        best_res_vec = -sol.fun

                chi2_m = best_rss / v_proj
                d_chi2 = max(0.0, chi2_null - chi2_m)
                bic_m = chi2_m + k * bic_pen
                ebic_m = chi2_m + k * ebic_pen
                res_proj = U_pool.T @ best_res_vec
                r2_proj = 1.0 - float(np.dot(res_proj, res_proj)) / max(y_proj_energy, 1.0e-12)
                return V8NestedModelFit(
                    model_name=model_name, k=k, free_params=free_params, params=best_p,
                    rss=best_rss, chi2=chi2_m, delta_chi2_vs_null=d_chi2,
                    bic=bic_m, ebic=ebic_m, delta_bic_vs_null=chi2_null - bic_m,
                    delta_ebic_vs_null=chi2_null - ebic_m, r2_projected=r2_proj, n_fev=total_fev,
                )

            models: dict[str, V8NestedModelFit] = {}
            models["M0_Null"] = _fit_nested("M0_Null", (), [])
            models["M1_Gain_Only"] = _fit_nested(
                "M1_Gain_Only", ("gamma",), [{"gamma": 0.4}, {"gamma": 1.2}], n_opt_starts=1
            )
            g1 = max(models["M1_Gain_Only"].params.gamma, 0.25)

            models["M2_Fast_Tag"] = _fit_nested(
                "M2_Fast_Tag", ("eta", "gamma"),
                [{"eta": 0.6, "gamma": g1}, {"eta": 1.5, "gamma": g1}, {"eta": 0.8, "gamma": 0.1}],
                n_opt_starts=1,
            )
            p2 = models["M2_Fast_Tag"].params
            e2, g2 = max(p2.eta, 0.4), max(p2.gamma, g1, 0.2)

            models["M3_STC_Core"] = _fit_nested(
                "M3_STC_Core", ("eta", "alpha", "gamma"),
                [
                    {"eta": e2, "alpha": 1.8, "gamma": g2},
                    {"eta": e2, "alpha": 3.5, "gamma": g2},
                    {"eta": 1.0, "alpha": 2.2, "gamma": 0.2},
                ],
                n_opt_starts=2,
            )
            p3 = models["M3_STC_Core"].params
            e3, a3, g3 = max(p3.eta, 0.4), max(p3.alpha, 1.0), max(p3.gamma, g2, 0.2)

            models["M4_Unified_Sym_STC"] = _fit_nested(
                "M4_Unified_Sym_STC", ("eta", "alpha", "beta", "gamma"),
                [
                    {"eta": e3, "alpha": a3, "beta": 0.5, "gamma": g3},
                    {"eta": e3, "alpha": a3, "beta": 1.4, "gamma": g3},
                    {"eta": 1.0, "alpha": 2.2, "beta": 0.9, "gamma": 0.8},
                ],
                n_opt_starts=2,
            )
            p4 = models["M4_Unified_Sym_STC"].params
            m5_starts = [
                {"eta": max(p4.eta, 0.4), "alpha": max(p4.alpha, 1.0), "beta": max(p4.beta, 0.2), "gamma": max(p4.gamma, 0.2), "rho": r0}
                for r0 in (0.20, 0.80, 0.50)
            ]
            models["M5_Unified_Directed_STC"] = _fit_nested(
                "M5_Unified_Directed_STC", ("eta", "alpha", "beta", "gamma", "rho"), m5_starts, n_opt_starts=2
            )

            for big, small in [
                ("M2_Fast_Tag", "M1_Gain_Only"),
                ("M3_STC_Core", "M2_Fast_Tag"),
                ("M4_Unified_Sym_STC", "M3_STC_Core"),
                ("M5_Unified_Directed_STC", "M4_Unified_Sym_STC"),
            ]:
                if models[big].rss > models[small].rss + 1.0e-9:
                    ms = models[small]
                    kb = models[big].k
                    c_fb = ms.rss / v_proj
                    models[big] = V8NestedModelFit(
                        model_name=big, k=kb, free_params=models[big].free_params, params=ms.params,
                        rss=ms.rss, chi2=c_fb, delta_chi2_vs_null=max(0.0, chi2_null - c_fb),
                        bic=c_fb + kb * bic_pen, ebic=c_fb + kb * ebic_pen,
                        delta_bic_vs_null=chi2_null - (c_fb + kb * bic_pen),
                        delta_ebic_vs_null=chi2_null - (c_fb + kb * ebic_pen),
                        r2_projected=ms.r2_projected, n_fev=models[big].n_fev,
                    )

            def _lrt(m_big: str, m_small: str) -> dict[str, float]:
                fb, fs = models[m_big], models[m_small]
                dc = max(0.0, fs.chi2 - fb.chi2)
                df = max(1, fb.k - fs.k)
                return {"delta_chi2": round(dc, 4), "df": int(df), "p_value": float(f"{float(chi2_dist.sf(dc, df)):.4e}")}

            lrt_tests = {
                "M5_vs_M0_Null": _lrt("M5_Unified_Directed_STC", "M0_Null"),
                "M5_vs_M4_Sym": _lrt("M5_Unified_Directed_STC", "M4_Unified_Sym_STC"),
                "M4_vs_M0_Null": _lrt("M4_Unified_Sym_STC", "M0_Null"),
                "M4_vs_M3_Core": _lrt("M4_Unified_Sym_STC", "M3_STC_Core"),
                "M3_vs_M2_Tag": _lrt("M3_STC_Core", "M2_Fast_Tag"),
                "M2_vs_M1_Gain": _lrt("M2_Fast_Tag", "M1_Gain_Only"),
                "M1_vs_M0_Null": _lrt("M1_Gain_Only", "M0_Null"),
            }

            winner_bic = min(V8_NESTED_MODELS, key=lambda m: models[m].bic)
            winner_ebic = min(V8_NESTED_MODELS, key=lambda m: models[m].ebic)
            p_full = models["M5_Unified_Directed_STC"].params
            p_win = models[winner_ebic].params

            p_jac = p_full if not p_full.is_null() else p_probe
            p_pairs, h_steps = [], []
            for nm in ("eta", "alpha", "beta", "gamma", "rho"):
                lo_p, hi_p = bounds_map[nm]
                val = float(getattr(p_jac, nm))
                vp, vm = min(hi_p, val + 1.0e-3), max(lo_p, val - 1.0e-3)
                p_pairs.append(p_jac.model_copy(update={nm: vp}))
                p_pairs.append(p_jac.model_copy(update={nm: vm}))
                h_steps.append(max(vp - vm, 1.0e-9))
            j_vals = eval_batch(p_pairs)
            J_5 = np.column_stack([(j_vals[2 * j] - j_vals[2 * j + 1]) / h_steps[j] for j in range(5)])
            svs_raw = np.linalg.svd(J_5, compute_uv=False)
            svs_5 = [round(float(s), 4) for s in svs_raw]
            cond_5 = round(float(svs_raw[0] / max(svs_raw[-1], 1.0e-12)), 2)

            boot_ci: dict[str, tuple[float, float]] = {
                nm: (round(float(getattr(p_full, nm)), 4), round(float(getattr(p_full, nm)), 4))
                for nm in ("eta", "alpha", "beta", "gamma", "rho")
            }
            boot_freq: dict[str, float] = {
                nm: float(float(getattr(p_full, nm)) >= self.inv_cfg.min_active_param)
                for nm in ("eta", "alpha", "beta", "gamma")
            }

            if run_bootstrap and self.inv_cfg.n_bootstrap > 0:
                rng_b = np.random.default_rng(self.inv_cfg.bootstrap_seed + 17)
                n_b = int(self.inv_cfg.n_bootstrap)
                x_hat = np.array([p_full.eta, p_full.alpha, p_full.beta, p_full.gamma, p_full.rho], dtype=np.float64)
                f_hat = eval_batch([p_full])[0]
                jtj = J_5.T @ J_5 + 1.0e-3 * np.eye(5)
                jtj_inv_jt = np.linalg.solve(jtj, J_5.T)

                proj_subj_list = [
                    (sv @ jtj_inv_jt[:, sl].T) if (sv is not None and sv.shape[0] >= 2) else None
                    for sv, sl in zip(subj_vecs_by_coh, ctx["coh_slices"])
                ]
                base_shift = jtj_inv_jt @ (y_obs - f_hat)
                samples = np.empty((n_b, 5), dtype=np.float64)
                lb5 = np.zeros(5, dtype=np.float64)
                ub5 = np.array(
                    [self.inv_cfg.eta_max, self.inv_cfg.alpha_max, self.inv_cfg.beta_max, self.inv_cfg.gamma_max, 1.0],
                    dtype=np.float64,
                )
                cov_asym = v_proj * np.linalg.inv(jtj)
                chol_asym = np.linalg.cholesky(0.5 * (cov_asym + cov_asym.T) + 1.0e-10 * np.eye(5))

                for b in range(n_b):
                    if has_all_subj:
                        delta_x = np.zeros(5, dtype=np.float64)
                        for ps in proj_subj_list:
                            ns = ps.shape[0]
                            idx_b = rng_b.integers(0, ns, size=ns)
                            delta_x += ps[idx_b].mean(axis=0) - ps.mean(axis=0)
                        xb = x_hat + base_shift + delta_x
                    else:
                        xb = x_hat + base_shift + chol_asym @ rng_b.standard_normal(5)
                    samples[b] = np.clip(xb, lb5, ub5)

                for j, nm in enumerate(("eta", "alpha", "beta", "gamma", "rho")):
                    lo_q, hi_q = np.percentile(samples[:, j], [2.5, 97.5])
                    boot_ci[nm] = (round(float(lo_q), 4), round(float(hi_q), 4))
                    if nm != "rho":
                        boot_freq[nm] = round(float(np.mean(samples[:, j] >= self.inv_cfg.min_active_param)), 4)

            red_diags = [
                {
                    "cohort_id": coh.cohort_id,
                    "obs_rms_raw_intra": round(rs["obs_rms_raw_intra"], 5),
                    "obs_rms_debiased_intra": round(rs["obs_rms_debiased_intra"], 5),
                    "obs_rms_debiased_cross": round(rs["obs_rms_debiased_cross"], 5),
                }
                for coh, rs in zip(cohorts, ctx["red_stats_list"])
            ]

            return V8NestedInversionResult(
                winner_bic=winner_bic,
                winner_ebic=winner_ebic,
                best_params=p_win,
                full_directed_params=p_full,
                projected_noise_var=round(v_proj, 4),
                bic_penalty_per_param=round(bic_pen, 4),
                ebic_penalty_per_param=round(ebic_pen, 4),
                n_effective_scans=n_eff_scans,
                models=models,
                lrt_tests=lrt_tests,
                bootstrap_ci_95=boot_ci,
                bootstrap_support_freq=boot_freq,
                jacobian_5param_svs=svs_5,
                jacobian_5param_cond=cond_5,
                channel_scale_diagnostics=ctx["scale_diags"],
                redistribution_diagnostics=red_diags,
            )
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
