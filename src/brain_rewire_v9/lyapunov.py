from __future__ import annotations

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov


def max_real_eigenvalue(J: np.ndarray) -> float:
    return float(np.max(np.real(np.linalg.eigvals(np.asarray(J, dtype=np.float64)))))


def choose_cayley_alpha(J: np.ndarray, alpha_min: float = 1.0e-4, alpha_max: float = 10.0) -> float:
    n = J.shape[-1]
    frob = float(np.linalg.norm(J))
    if not np.isfinite(frob) or frob <= 1.0e-12:
        return 1.0
    return float(np.clip(np.sqrt(float(n)) / frob, alpha_min, alpha_max))


def cayley_transform(J: np.ndarray, Sigma_in: np.ndarray, alpha: float | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    n = J.shape[-1]
    eye = np.eye(n, dtype=np.float64)
    a = choose_cayley_alpha(J) if alpha is None else float(alpha)
    B = eye - a * J
    A_tilde = np.linalg.solve(B, eye + a * J)
    tmp = np.linalg.solve(B, Sigma_in)
    Q_tilde = 2.0 * a * np.linalg.solve(B, tmp.T).T
    Q_tilde = 0.5 * (Q_tilde + Q_tilde.T)
    return A_tilde, Q_tilde, a


def solve_lyapunov_smith(A: np.ndarray, Q: np.ndarray, max_iters: int = 26, tol: float = 1.0e-13) -> np.ndarray:
    S = 0.5 * (Q + Q.T)
    Ak = A.copy()
    for _ in range(max_iters):
        delta = Ak @ S @ Ak.T
        S_next = S + delta
        denom = max(float(np.linalg.norm(S_next)), 1.0e-12)
        S = S_next
        if float(np.linalg.norm(delta)) / denom <= tol:
            break
        Ak = Ak @ Ak
    return 0.5 * (S + S.T)


def solve_continuous_lyapunov_cayley_smith(
    J: np.ndarray,
    Sigma_in: np.ndarray,
    alpha: float | None = None,
    max_iters: int = 26,
    tol: float = 1.0e-12,
) -> np.ndarray:
    A_tilde, Q_tilde, _ = cayley_transform(J, Sigma_in, alpha=alpha)
    return solve_lyapunov_smith(A_tilde, Q_tilde, max_iters=max_iters, tol=tol)


def continuous_lyapunov_vjp(
    J: np.ndarray,
    Sigma: np.ndarray,
    grad_Sigma: np.ndarray,
    max_iters: int = 26,
    tol: float = 1.0e-12,
) -> tuple[np.ndarray, np.ndarray]:
    G = 0.5 * (grad_Sigma + grad_Sigma.T)
    P = solve_continuous_lyapunov_cayley_smith(J.T, G, max_iters=max_iters, tol=tol)
    P = 0.5 * (P + P.T)
    grad_J = 2.0 * (P @ Sigma)
    return grad_J, P


def continuous_lyapunov_residual(J: np.ndarray, Sigma_in: np.ndarray, Sigma: np.ndarray) -> float:
    R = J @ Sigma + Sigma @ J.T + Sigma_in
    denom = max(float(np.linalg.norm(Sigma_in)), 1.0e-12)
    return float(np.linalg.norm(R)) / denom


def solve_continuous_lyapunov_scipy_ref(J: np.ndarray, Sigma_in: np.ndarray) -> np.ndarray:
    S = solve_continuous_lyapunov(J, -Sigma_in)
    return 0.5 * (S + S.T)


def mou_sample_at_dt(
    J: np.ndarray, Sigma_in: np.ndarray, dt_sec: float, max_iters: int = 26, tol: float = 1.0e-12
) -> dict[str, np.ndarray]:
    Sigma0 = solve_continuous_lyapunov_cayley_smith(J, Sigma_in, max_iters=max_iters, tol=tol)
    alff = np.maximum(np.diag(Sigma0), 1.0e-12)
    sd = np.sqrt(alff)
    inv_sd = 1.0 / sd
    fc0 = np.clip(Sigma0 * np.outer(inv_sd, inv_sd), -1.0, 1.0)
    np.fill_diagonal(fc0, 1.0)
    fc0 = 0.5 * (fc0 + fc0.T)
    M = np.real(expm(J * float(dt_sec)))
    Sigma_lag = M @ Sigma0
    fc_lag = np.clip(Sigma_lag * np.outer(inv_sd, inv_sd), -1.0, 1.0)
    fc_lag_asym = fc_lag - fc_lag.T
    return {
        "Sigma0": Sigma0,
        "FC0": fc0,
        "ALFF": alff,
        "M_dt": M,
        "FC_lag": fc_lag,
        "FC_lag_asym": fc_lag_asym,
    }
