"""Quan sát cục bộ của mỗi UAV – công thức (19).

o_m = [q_m/L, e_m/E0, ℓ_m/K, ℓ_h/K, {(w_k − q_m)/L, D_k/D_max, T_k^max/T_max} với N_o thiết bị gần nhất]
Kích thước 5 + 4·N_o = 37, không phụ thuộc số thiết bị K.
"""
import numpy as np

from ..config import EnvConfig


def observation_dim(cfg: EnvConfig) -> int:
    return 5 + 4 * cfg.N_o


def build_observations(q, energy, load_m, load_h, w, D, Tmax, cfg: EnvConfig):
    M, K = len(q), len(w)
    D_norm, T_norm = cfg.D_range[1], cfg.Tmax_range[1]
    obs = np.zeros((M, observation_dim(cfg)), dtype=np.float32)
    for m in range(M):
        rel = w - q[m]
        idx = np.argsort(np.linalg.norm(rel, axis=1))[: cfg.N_o]        # N_o thiết bị gần nhất
        feats = np.concatenate([rel[idx] / cfg.L, (D[idx] / D_norm)[:, None],
                                (Tmax[idx] / T_norm)[:, None]], axis=1)
        dev = np.zeros(4 * cfg.N_o)
        dev[: feats.size] = feats.reshape(-1)                            # đệm 0 nếu K < N_o
        obs[m, :5] = [q[m, 0] / cfg.L, q[m, 1] / cfg.L, energy[m] / cfg.E0_uav,
                      load_m[m] / K, load_h / K]
        obs[m, 5:] = dev
    return obs
