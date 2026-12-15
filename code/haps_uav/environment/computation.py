"""Tính toán, độ trễ, năng lượng và chi phí – Mục 2.2–2.3 và công thức (27)."""
import numpy as np

from ..config import EnvConfig


def local_cost(x_loc, D, c, cfg: EnvConfig):
    """(5)–(6): độ trễ và năng lượng xử lý cục bộ phần x_loc."""
    DC = D * c
    return x_loc * DC / cfg.f_loc, cfg.kappa * x_loc * DC * cfg.f_loc ** 2


def offload_cost(x, R, f, D, c, cfg: EnvConfig):
    """(7)–(8): độ trễ (truyền + tính) và năng lượng truyền của phần x gửi đi."""
    T, E = np.zeros(len(x)), np.zeros(len(x))
    m = x > 0
    bits = x[m] * D[m]
    T[m] = bits / R[m] + bits * c[m] / f[m]
    E[m] = cfg.p_k * bits / R[m]
    return T, E


def slot_cost(T_k, E_k, Tmax, cfg: EnvConfig):
    """(10): J(t) = (1/K) Σ [α·T/T0 + β·E/E0 + γ·1{T > T_max}]. Trả về (J, v_k)."""
    v_k = (T_k > Tmax).astype(np.float64)
    J = np.mean(cfg.w_alpha * T_k / cfg.T0 + cfg.w_beta * E_k / cfg.E0 + cfg.w_gamma * v_k)
    return float(J), v_k


def shared_reward(J, fly_energy_total, n_rep, n_idle, M, cfg: EnvConfig):
    """(27): r = −[J + λ_F·E_fly + λ_C·N_rep/M + λ_I·N_idle/M]."""
    return -(J + cfg.lambda_F * fly_energy_total + cfg.lambda_C * n_rep / M
             + cfg.lambda_I * n_idle / M)
