"""Mô hình truyền thông – Mục 2.1 của bài báo, công thức (3)–(4).

Ba biến thể (EnvConfig.channel):
  nominal      – suy hao β0·d^-α
  los          – LoS theo xác suất góc ngẩng (a, b); NLoS chịu thêm suy hao χ dB
  interference – mọi UAV dùng chung một băng, nhiễu từ thiết bị của UAV khác (ψ)
"""
import numpy as np

from ..config import EnvConfig


def channel_gain(d3, horiz, H, alpha, cfg: EnvConfig, rng):
    """Độ lợi kênh β0·d^-α (giảm thêm χ khi rơi vào NLoS ở biến thể 'los')."""
    g = cfg.beta0 * d3 ** (-alpha)
    if cfg.channel == "los":
        theta = np.degrees(np.arctan2(H, horiz))                      # góc ngẩng (độ)
        p_los = 1.0 / (1.0 + cfg.los_a * np.exp(-cfg.los_b * (theta - cfg.los_a)))
        is_los = rng.random(np.shape(d3)) < p_los                     # mỗi liên kết, mỗi slot
        g = np.where(is_los, g, g * 10 ** (-cfg.nlos_chi_db / 10))
    return g


def shannon_rate(b, gain, p, noise_density):
    """(4): R = b·log2(1 + p·gain / (N·b)); R = 0 khi không cấp băng thông."""
    R = np.zeros_like(b)
    m = b > 0
    R[m] = b[m] * np.log2(1 + p * gain[m] / (noise_density[m] * b[m]))
    return R


def uplink_rates(w, haps_xy, hd, m_k, uav_sets, b_uav, b_hap, cfg: EnvConfig, rng):
    """Tốc độ đường lên tới UAV phục vụ và tới HAPS của mọi thiết bị."""
    K, M = len(w), hd.shape[1]
    # --- tới UAV phục vụ, (3) với n = m
    horiz = hd[np.arange(K), m_k]
    d3 = np.sqrt(horiz ** 2 + cfg.H_u ** 2)
    gain = channel_gain(d3, horiz, cfg.H_u, cfg.alpha_m, cfg, rng)
    noise = np.full(K, cfg.N0)
    if cfg.channel == "interference":
        psi = 10 ** (cfg.interf_psi_db / 10)
        g_all = cfg.beta0 * np.sqrt(hd ** 2 + cfg.H_u ** 2) ** (-cfg.alpha_m)    # K x M
        for m, S in enumerate(uav_sets):
            others = np.concatenate([uav_sets[j] for j in range(M) if j != m]
                                    or [np.zeros(0, dtype=int)]).astype(int)
            noise[S] += psi * np.sum(cfg.p_k * g_all[others, m]) / cfg.B_m
    R_uav = shannon_rate(b_uav, gain, cfg.p_k, noise)
    # --- tới HAPS, (3) với n = h
    horiz_h = np.linalg.norm(w - haps_xy, axis=1)
    d3h = np.sqrt(horiz_h ** 2 + cfg.H_h ** 2)
    gain_h = channel_gain(d3h, horiz_h, cfg.H_h, cfg.alpha_h, cfg, rng)
    R_hap = shannon_rate(b_hap, gain_h, cfg.p_k, np.full(K, cfg.N0))
    return R_uav, R_hap
