from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov


def spectral_radius(M: np.ndarray) -> float:
    eigvals = np.linalg.eigvals(np.asarray(M, dtype=np.float64))
    return float(np.max(np.abs(eigvals))) if eigvals.size else 0.0


def solve_lyapunov_smith_numpy(
    M: np.ndarray,
    Q: np.ndarray,
    max_iters: int = 20,
    tol: float = 1.0e-12,
    check_stability: bool = False,
) -> np.ndarray:
    A = np.array(M, dtype=np.float64, copy=True)
    S = np.array(Q, dtype=np.float64, copy=True)
    if check_stability:
        if A.ndim == 2:
            rho = spectral_radius(A)
            if rho >= 1.0:
                raise ValueError(f"Unstable transition matrix M: spectral radius {rho:.6f} >= 1.0")
        else:
            for idx in np.ndindex(A.shape[:-2]):
                rho = spectral_radius(A[idx])
                if rho >= 1.0:
                    raise ValueError(
                        f"Unstable transition matrix M at batch {idx}: spectral radius {rho:.6f} >= 1.0"
                    )

    for _ in range(max_iters):
        At = np.swapaxes(A, -1, -2)
        delta = A @ S @ At
        S = S + delta
        A = A @ A
        if tol is not None:
            delta_norm = float(np.max(np.abs(delta)))
            s_norm = float(np.max(np.abs(S))) + 1e-12
            if delta_norm <= tol * s_norm and float(np.max(np.abs(A))) <= tol:
                break

    return 0.5 * (S + np.swapaxes(S, -1, -2))


def max_real_eigenvalue(J: np.ndarray) -> float:
    eigs = np.linalg.eigvals(np.asarray(J, dtype=np.float64))
    return float(np.max(np.real(eigs))) if eigs.size else -np.inf


def continuous_lyapunov_residual(J: np.ndarray, Sigma_in: np.ndarray, Sigma: np.ndarray) -> float:
    J64 = np.asarray(J, dtype=np.float64)
    Q64 = np.asarray(Sigma_in, dtype=np.float64)
    S64 = np.asarray(Sigma, dtype=np.float64)
    res = J64 @ S64 + S64 @ J64.T + Q64
    denom = float(
        np.linalg.norm(Q64, ord="fro")
        + np.linalg.norm(J64, ord="fro") * np.linalg.norm(S64, ord="fro")
        + 1.0e-12
    )
    return float(np.linalg.norm(res, ord="fro") / denom)


def choose_cayley_alpha(J: np.ndarray) -> float:
    J64 = np.asarray(J, dtype=np.float64)
    n = J64.shape[-1]
    scale = float(np.linalg.norm(J64, ord="fro")) / max(np.sqrt(float(n)), 1.0)
    if not np.isfinite(scale) or scale <= 1.0e-8:
        return 1.0
    return float(np.clip(1.0 / scale, 0.05, 10.0))


def solve_continuous_lyapunov_scipy_reference(J: np.ndarray, Sigma_in: np.ndarray) -> np.ndarray:
    J64 = np.asarray(J, dtype=np.float64)
    Q64 = np.asarray(Sigma_in, dtype=np.float64)
    Q64 = 0.5 * (Q64 + Q64.T)
    Sigma = solve_continuous_lyapunov(J64, -Q64)
    return 0.5 * (Sigma + Sigma.T)


def cayley_transform_numpy(
    J: np.ndarray,
    Sigma_in: np.ndarray,
    alpha: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    J64 = np.asarray(J, dtype=np.float64)
    Q64 = np.asarray(Sigma_in, dtype=np.float64)
    Q64 = 0.5 * (Q64 + np.swapaxes(Q64, -1, -2))
    n = J64.shape[-1]
    eye = np.eye(n, dtype=np.float64)
    a = choose_cayley_alpha(J64) if alpha is None else float(alpha)
    if a <= 0.0:
        raise ValueError(f"Cayley parameter alpha must be strictly positive, got {a}")

    B = eye - a * J64
    A_tilde = np.linalg.solve(B, eye + a * J64)
    Z = np.linalg.solve(B, Q64)
    Q_tilde = (2.0 * a) * np.swapaxes(np.linalg.solve(B, np.swapaxes(Z, -1, -2)), -1, -2)
    Q_tilde = 0.5 * (Q_tilde + np.swapaxes(Q_tilde, -1, -2))
    return A_tilde, Q_tilde, a


def solve_continuous_lyapunov_cayley_smith_numpy(
    J: np.ndarray,
    Sigma_in: np.ndarray,
    alpha: float | None = None,
    max_iters: int = 24,
    tol: float = 1.0e-14,
    check_stability: bool = False,
) -> np.ndarray:
    J64 = np.asarray(J, dtype=np.float64)
    if check_stability:
        if J64.ndim == 2:
            absc = max_real_eigenvalue(J64)
            if absc >= 0.0:
                raise ValueError(f"Non-Hurwitz generator J: max Re(lambda) = {absc:.6f} >= 0")
        else:
            for idx in np.ndindex(J64.shape[:-2]):
                absc = max_real_eigenvalue(J64[idx])
                if absc >= 0.0:
                    raise ValueError(
                        f"Non-Hurwitz generator J at batch {idx}: max Re(lambda) = {absc:.6f} >= 0"
                    )

    A_tilde, Q_tilde, _a = cayley_transform_numpy(J64, Sigma_in, alpha=alpha)
    Sigma = solve_lyapunov_smith_numpy(
        A_tilde, Q_tilde, max_iters=max_iters, tol=tol, check_stability=False
    )
    return 0.5 * (Sigma + np.swapaxes(Sigma, -1, -2))


def continuous_lyapunov_vjp_numpy(
    J: np.ndarray,
    Sigma_in: np.ndarray,
    Sigma: np.ndarray,
    grad_Sigma: np.ndarray,
    alpha: float | None = None,
    max_iters: int = 24,
    tol: float = 1.0e-14,
) -> tuple[np.ndarray, np.ndarray]:
    J64 = np.asarray(J, dtype=np.float64)
    S64 = np.asarray(Sigma, dtype=np.float64)
    G = np.asarray(grad_Sigma, dtype=np.float64)
    G_sym = 0.5 * (G + G.T)
    P = solve_continuous_lyapunov_cayley_smith_numpy(
        J64.T, G_sym, alpha=alpha, max_iters=max_iters, tol=tol, check_stability=False
    )
    grad_Sigma_in = 0.5 * (P + P.T)
    grad_J = 2.0 * (P @ S64)
    return grad_J, grad_Sigma_in


@dataclass
class MOUSampledReadouts:

    tr_sec: float
    Sigma0: np.ndarray
    M_tr: np.ndarray
    Q_tr: np.ndarray
    Sigma_lag: np.ndarray
    FC0: np.ndarray
    ALFF: np.ndarray
    FC_lag: np.ndarray
    FC_lag_asym: np.ndarray


def mou_sample_at_tr(
    J: np.ndarray,
    Sigma_in: np.ndarray,
    tr_sec: float,
    alpha: float | None = None,
    max_iters: int = 24,
    tol: float = 1.0e-14,
) -> MOUSampledReadouts:
    J64 = np.asarray(J, dtype=np.float64)
    Q_in = 0.5 * (np.asarray(Sigma_in, dtype=np.float64) + np.asarray(Sigma_in, dtype=np.float64).T)
    dt = float(tr_sec)
    if dt <= 0.0:
        raise ValueError(f"TR must be strictly positive, got {dt}")

    Sigma0 = solve_continuous_lyapunov_cayley_smith_numpy(
        J64, Q_in, alpha=alpha, max_iters=max_iters, tol=tol, check_stability=False
    )
    M_tr = expm(J64 * dt)
    Q_tr = Sigma0 - M_tr @ Sigma0 @ M_tr.T
    Q_tr = 0.5 * (Q_tr + Q_tr.T)

    alff = np.maximum(np.diag(Sigma0), 1.0e-12)
    std = np.sqrt(alff)
    denom = np.outer(std, std)
    fc0 = np.clip(Sigma0 / denom, -1.0, 1.0)
    np.fill_diagonal(fc0, 1.0)
    fc0 = 0.5 * (fc0 + fc0.T)

    Sigma_lag = M_tr @ Sigma0
    fc_lag = np.clip(Sigma_lag / denom, -1.0, 1.0)
    fc_lag_asym = 0.5 * (fc_lag - fc_lag.T)

    return MOUSampledReadouts(
        tr_sec=dt,
        Sigma0=Sigma0,
        M_tr=M_tr,
        Q_tr=Q_tr,
        Sigma_lag=Sigma_lag,
        FC0=fc0,
        ALFF=alff,
        FC_lag=fc_lag,
        FC_lag_asym=fc_lag_asym,
    )
