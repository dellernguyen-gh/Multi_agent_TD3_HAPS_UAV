"""Bản đồ quyết định (decision map) – Mục 3 của bài báo.

Chuyển hành động 5 chiều của mỗi UAV thành các biến của bài toán P1:
  (22)–(23) đổi hành động sang miền vật lý: ū, h̄, g⁺
  liên kết mỗi thiết bị với UAV gần nhất trong vùng phủ
  (24)      hệ số quá tải ζ_m
  (25), (2) tỉ lệ offload ρ_k, tỉ lệ HAPS η_k và ba phần x_loc, x_uav, x_haps
  (26)      phân bổ CPU f_{k,n} và băng thông b_{k,n} theo nhu cầu
"""
import numpy as np

from ..config import EnvConfig


def action_to_controls(actions, cfg: EnvConfig):
    """a_m = [δx, δy, u, h, g] ∈ [-1, 1]^5  ->  (δx, δy, ū, h̄, g⁺)."""
    a = np.clip(np.asarray(actions, dtype=np.float64).reshape(-1, 5), -1, 1)
    dx, dy, u, h, g = a.T
    u_bar = (u + 1) / 2                                                   # (22)
    h_bar = (h + 1) / 2
    g_plus = cfg.g_min + (cfg.g_max - cfg.g_min) * (g + 1) / 2            # (23)
    if cfg.fixed_exponent:                                                # Bảng 4
        g_plus = np.ones(len(a))
    return dx, dy, u_bar, h_bar, g_plus


def associate(w, q, cfg: EnvConfig):
    """Liên kết thiết bị với UAV gần nhất (theo khoảng cách ngang).

    Trả về (ma trận khoảng cách K×M, m_k, covered, N_m).
    """
    hd = np.linalg.norm(w[:, None, :] - q[None, :, :], axis=2)
    m_k = np.argmin(hd, axis=1)
    covered = hd[np.arange(len(w)), m_k] <= cfg.coverage
    N_m = np.array([np.sum(covered & (m_k == m)) for m in range(len(q))])
    return hd, m_k, covered, N_m


def offloading_split(u_bar, h_bar, m_k, covered, N_m, cfg: EnvConfig):
    """(24), (25), (2): trả về (ρ, η, x_loc, x_uav, x_haps)."""
    K, M = len(m_k), len(N_m)
    zeta = np.maximum(0.0, (N_m - K / M) / (K / M))                       # (24)
    rho = np.where(covered, u_bar[m_k], cfg.rho_out)
    eta_cov = np.clip((cfg.omega0 + cfg.omega1 * zeta[m_k]) * h_bar[m_k], 0.0, cfg.eta_max)
    eta = np.where(covered, eta_cov, 1.0)        # thiết bị ngoài vùng phủ: chỉ HAPS
    return rho, eta, 1 - rho, rho * (1 - eta), rho * eta                  # (2)


def proportional_allocation(S, x, D, c, Tmax, F, B, g, cfg: EnvConfig):
    """(26): chia CPU theo (nhu cầu tính toán)^g và băng thông theo lượng dữ liệu."""
    if len(S) == 0:
        return np.zeros(0), np.zeros(0)
    if cfg.equal_split:                                                   # Bảng 4
        n = len(S)
        return np.full(n, F / n), np.full(n, B / n)
    z = np.maximum(x[S] * D[S] * c[S] / Tmax[S], cfg.eps_z)
    nu = np.maximum(x[S] * D[S], cfg.eps_nu)
    zg = (z / z.max()) ** g        # chuẩn hoá trước khi lũy thừa: tránh tràn số
    return F * zg / zg.sum(), B * nu / nu.sum()


def allocate_resources(m_k, covered, x_uav, x_hap, D, c, Tmax, g_plus, cfg: EnvConfig):
    """Phân bổ tại mọi UAV và tại HAPS.

    Trả về (f_uav, b_uav, f_hap, b_hap, danh sách tập thiết bị mỗi UAV, tập thiết bị HAPS).
    """
    K, M = len(m_k), len(g_plus)
    f_uav, b_uav = np.zeros(K), np.zeros(K)
    uav_sets = []
    for m in range(M):
        S = np.where((m_k == m) & covered & (x_uav > 0))[0]
        uav_sets.append(S)
        f_uav[S], b_uav[S] = proportional_allocation(S, x_uav, D, c, Tmax, cfg.F_m, cfg.B_m, g_plus[m], cfg)
    S_h = np.where(x_hap > 0)[0]
    f_hap, b_hap = np.zeros(K), np.zeros(K)
    f_hap[S_h], b_hap[S_h] = proportional_allocation(S_h, x_hap, D, c, Tmax, cfg.F_h, cfg.B_h, cfg.g_h, cfg)
    return f_uav, b_uav, f_hap, b_hap, uav_sets, S_h
