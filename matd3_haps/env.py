"""Môi trường mô phỏng HAPS hỗ trợ nhiều UAV làm máy chủ biên trên không.

Mỗi UAV là một tác tử (agent). Ở mỗi time slot, UAV m chọn hành động 5 chiều
    a_m = [δx, δy, u, h, g] ∈ [-1, 1]^5                          (công thức 20)
và "bản đồ quyết định" (decision map) tất định chuyển hành động đó thành:
  - vị trí lệnh của UAV (21), cắt vào vùng phục vụ, sửa khoảng cách an toàn,
    co theo năng lượng pin còn lại;
  - tỉ lệ offload ρ_k và tỉ lệ gửi lên HAPS η_k của từng thiết bị (22), (24), (25);
  - phân bổ CPU f_{k,n} và băng thông b_{k,n} theo nhu cầu (26).
Sau đó tính tốc độ truyền (4), độ trễ, năng lượng (5)–(9), chi phí J(t) (10)
và phần thưởng chung r(t) (27).

Số hiệu công thức trong chú thích khớp với bài báo.
"""
from __future__ import annotations

import numpy as np

from .config import EnvConfig


class HapsUavEnv:
    ACT_DIM = 5

    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.M, self.K = cfg.M, cfg.K
        self.obs_dim = 5 + 4 * cfg.N_o          # = 37 với N_o = 8 (khớp Bảng 6)
        self.act_dim = self.ACT_DIM
        # Hằng số chuẩn hoá quan sát: đầu trên của khoảng trong Bảng 2
        self.D_norm = cfg.D_range[1]
        self.Tmax_norm = cfg.Tmax_range[1]
        self.haps_xy = np.array([cfg.L / 2, cfg.L / 2])   # HAPS ở trên tâm vùng
        self.rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None):
        c = self.cfg
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        # [GIẢ ĐỊNH] UAV bắt đầu cách đều trên đường tròn quanh tâm
        ang = 2 * np.pi * np.arange(self.M) / self.M + np.pi / 2
        r = c.init_radius * c.L
        self.q = self.haps_xy + r * np.stack([np.cos(ang), np.sin(ang)], axis=1)
        self.e = np.full(self.M, c.E0_uav)              # pin còn lại
        self.load_m = np.zeros(self.M)                  # tải slot trước tại UAV
        self.load_h = 0.0                               # tải slot trước tại HAPS
        # Thiết bị: vị trí đều ngẫu nhiên, vận tốc ngẫu nhiên ≤ 1.5 m/s
        self.w = self.rng.uniform(0, c.L, size=(self.K, 2))
        self._new_velocity(np.ones(self.K, dtype=bool))
        self._new_tasks()
        return self._obs()

    def _new_velocity(self, mask):
        n = int(mask.sum())
        sp = self.rng.uniform(0, self.cfg.user_speed_max, n)
        th = self.rng.uniform(0, 2 * np.pi, n)
        if not hasattr(self, "w_dot"):
            self.w_dot = np.zeros((self.K, 2))
        self.w_dot[mask] = np.stack([sp * np.cos(th), sp * np.sin(th)], axis=1)

    def _new_tasks(self):
        c = self.cfg
        D, cyc, Tm = c.task_values()
        K = self.K
        self.D = np.full(K, D) if D is not None else self.rng.uniform(*c.D_range, K)
        self.c = np.full(K, cyc) if cyc is not None else self.rng.uniform(*c.c_range, K)
        self.Tmax = np.full(K, Tm) if Tm is not None else self.rng.uniform(*c.Tmax_range, K)

    # ------------------------------------------------------------ quan sát (19)
    def _obs(self):
        c = self.cfg
        obs = np.zeros((self.M, self.obs_dim), dtype=np.float32)
        for m in range(self.M):
            rel = self.w - self.q[m]
            dist = np.linalg.norm(rel, axis=1)
            idx = np.argsort(dist)[: c.N_o]             # N_o thiết bị gần nhất
            feats = np.concatenate([
                rel[idx] / c.L,
                (self.D[idx] / self.D_norm)[:, None],
                (self.Tmax[idx] / self.Tmax_norm)[:, None],
            ], axis=1)
            o = np.zeros(4 * c.N_o)
            o[: feats.size] = feats.reshape(-1)         # đệm 0 nếu K < N_o
            obs[m, :5] = [self.q[m, 0] / c.L, self.q[m, 1] / c.L,
                          self.e[m] / c.E0_uav, self.load_m[m] / self.K,
                          self.load_h / self.K]
            obs[m, 5:] = o
        return obs

    # --------------------------------------------------------------- bước
    def step(self, actions):
        c = self.cfg
        a = np.clip(np.asarray(actions, dtype=np.float64).reshape(self.M, 5), -1, 1)
        dx, dy, u, h, g = a.T

        # ---- (21)-(23): đổi hành động sang miền vật lý
        u_bar = (u + 1) / 2
        h_bar = (h + 1) / 2
        g_plus = c.g_min + (c.g_max - c.g_min) * (g + 1) / 2
        if c.fixed_exponent:
            g_plus = np.ones(self.M)

        # ---- Di chuyển UAV, (1), (15)-(18)
        n_rep, e_fly = self._move_uavs(dx, dy)

        # ---- Liên kết thiết bị – UAV gần nhất trong vùng phủ
        hd = np.linalg.norm(self.w[:, None, :] - self.q[None, :, :], axis=2)  # K x M
        m_k = np.argmin(hd, axis=1)
        covered = hd[np.arange(self.K), m_k] <= c.coverage
        N_m = np.array([np.sum(covered & (m_k == m)) for m in range(self.M)])
        zeta = np.maximum(0.0, (N_m - self.K / self.M) / (self.K / self.M))   # (24)

        # ---- (25): tỉ lệ offload và tỉ lệ HAPS
        rho = np.where(covered, u_bar[m_k], c.rho_out)
        eta_cov = np.clip((c.omega0 + c.omega1 * zeta[m_k]) * h_bar[m_k], 0.0, c.eta_max)
        eta = np.where(covered, eta_cov, 1.0)

        # ---- (2): chia khối lượng công việc
        x_loc = 1 - rho
        x_uav = rho * (1 - eta)
        x_hap = rho * eta

        # ---- (26): phân bổ CPU và băng thông
        f_uav, b_uav = np.zeros(self.K), np.zeros(self.K)
        uav_sets = []
        for m in range(self.M):
            S = np.where((m_k == m) & covered & (x_uav > 0))[0]
            uav_sets.append(S)
            f_uav[S], b_uav[S] = self._allocate(S, x_uav, c.F_m, c.B_m, g_plus[m])
        S_h = np.where(x_hap > 0)[0]
        f_hap, b_hap = np.zeros(self.K), np.zeros(self.K)
        f_hap[S_h], b_hap[S_h] = self._allocate(S_h, x_hap, c.F_h, c.B_h, c.g_h)

        # ---- (3)-(4): tốc độ truyền
        R_uav, R_hap = self._rates(m_k, hd, uav_sets, S_h, b_uav, b_hap)

        # ---- (5)-(9): độ trễ và năng lượng
        DC = self.D * self.c
        T_loc = x_loc * DC / c.f_loc
        E_loc = c.kappa * x_loc * DC * c.f_loc ** 2
        T_uav, E_uav = self._offload_cost(x_uav, R_uav, f_uav)
        T_hap, E_hap = self._offload_cost(x_hap, R_hap, f_hap)
        T_k = np.maximum.reduce([T_loc, T_uav, T_hap])
        E_k = E_loc + E_uav + E_hap
        v_k = (T_k > self.Tmax).astype(np.float64)

        # ---- (10): chi phí slot
        J = np.mean(c.w_alpha * T_k / c.T0 + c.w_beta * E_k / c.E0 + c.w_gamma * v_k)

        # ---- (27): phần thưởng chung
        n_idle = np.sum((N_m == 0) & (u_bar > c.u_idle))
        reward = -(J + c.lambda_F * e_fly.sum() + c.lambda_C * n_rep / self.M
                   + c.lambda_I * n_idle / self.M)

        # ---- tải slot trước cho quan sát kế tiếp
        self.load_m = np.array([len(S) for S in uav_sets], dtype=np.float64)
        self.load_h = float(len(S_h))

        info = {
            "cost": float(J),
            "latency": float(T_k.mean()),
            "energy": float(E_k.mean()),
            "violation": float(v_k.mean()),
            "projections": float(n_rep),
            "fly_energy": float(e_fly.sum()),
            "offload_ratio": float(rho.mean()),
            "haps_share": float(eta.mean()),
            "covered": float(covered.mean()),
            "idle": float(n_idle),
        }

        # ---- thiết bị di chuyển, nhiệm vụ mới
        self._move_users()
        self._new_tasks()
        self.t += 1
        done = self.t >= c.T
        return self._obs(), float(reward), done, info

    # -------------------------------------------------------- các hàm phụ
    def _move_uavs(self, dx, dy):
        """Cập nhật vị trí UAV. Trả về (số lần chiếu/sửa, năng lượng bay mỗi UAV)."""
        c = self.cfg
        q_old = self.q.copy()
        cmd = q_old + c.V_max * c.dt * np.stack([dx, dy], axis=1)
        # Cắt vào vùng phục vụ Π(.)
        clipped = np.clip(cmd, 0.0, c.L)
        n_rep = int(np.sum(np.any(np.abs(clipped - cmd) > 1e-9, axis=1)))
        # Co độ dời theo năng lượng pin còn lại; UAV hết pin đứng yên (hover)
        disp = clipped - q_old
        dist = np.linalg.norm(disp, axis=1)
        max_dist = self.e / c.rho_fly
        scale = np.where(dist > max_dist, max_dist / np.maximum(dist, 1e-12), 1.0)
        q_new = q_old + disp * scale[:, None]
        # Sửa từng cặp để khôi phục khoảng cách an toàn d_min
        viol = 0
        for i in range(self.M):
            for j in range(i + 1, self.M):
                if np.linalg.norm(q_new[i] - q_new[j]) < c.d_min:
                    viol += 1
        for _ in range(20):
            ok = True
            for i in range(self.M):
                for j in range(i + 1, self.M):
                    diff = q_new[i] - q_new[j]
                    d = np.linalg.norm(diff)
                    if d < c.d_min - 1e-6:
                        ok = False
                        u = diff / d if d > 1e-9 else self.rng.normal(size=2)
                        u = u / np.linalg.norm(u)
                        shift = (c.d_min - d) / 2 + 1e-3
                        q_new[i] += u * shift
                        q_new[j] -= u * shift
            q_new = np.clip(q_new, 0.0, c.L)
            if ok:
                break
        n_rep += viol
        e_fly = c.rho_fly * np.linalg.norm(q_new - q_old, axis=1)
        e_fly = np.minimum(e_fly, self.e)
        self.e = self.e - e_fly
        self.q = q_new
        return n_rep, e_fly

    def _allocate(self, S, x, F, B, g):
        """Công thức (26): chia CPU theo (nhu cầu)^g và băng thông theo dữ liệu."""
        c = self.cfg
        if len(S) == 0:
            return np.zeros(0), np.zeros(0)
        if c.equal_split:
            n = len(S)
            return np.full(n, F / n), np.full(n, B / n)
        z = np.maximum(x[S] * self.D[S] * self.c[S] / self.Tmax[S], c.eps_z)
        nu = np.maximum(x[S] * self.D[S], c.eps_nu)
        # chuẩn hoá trước khi lũy thừa để tránh tràn số (không đổi tỉ lệ)
        zg = (z / z.max()) ** g
        return F * zg / zg.sum(), B * nu / nu.sum()

    def _gain(self, d3, horiz, H, alpha):
        """Độ lợi kênh β0 d^-α; với biến thể LoS/NLoS thì giảm thêm χ khi NLoS."""
        c = self.cfg
        g = c.beta0 * d3 ** (-alpha)
        if c.channel == "los":
            theta = np.degrees(np.arctan2(H, horiz))
            p_los = 1.0 / (1.0 + c.los_a * np.exp(-c.los_b * (theta - c.los_a)))
            is_los = self.rng.random(np.shape(d3)) < p_los
            g = np.where(is_los, g, g * 10 ** (-c.nlos_chi_db / 10))
        return g

    def _rates(self, m_k, hd, uav_sets, S_h, b_uav, b_hap):
        c = self.cfg
        K = self.K
        R_uav, R_hap = np.zeros(K), np.zeros(K)
        # --- tới UAV phục vụ
        horiz = hd[np.arange(K), m_k]
        d3 = np.sqrt(horiz ** 2 + c.H_u ** 2)                       # (3)
        gain = self._gain(d3, horiz, c.H_u, c.alpha_m)
        noise_dens = np.full(K, c.N0)
        if c.channel == "interference":
            # mọi UAV dùng chung một băng: nhiễu từ thiết bị của UAV khác
            psi = 10 ** (c.interf_psi_db / 10)
            d3_all = np.sqrt(hd ** 2 + c.H_u ** 2)                  # K x M
            g_all = c.beta0 * d3_all ** (-c.alpha_m)
            for m, S in enumerate(uav_sets):
                others = np.concatenate([uav_sets[j] for j in range(self.M) if j != m]
                                        or [np.zeros(0, dtype=int)]).astype(int)
                I = psi * np.sum(c.p_k * g_all[others, m]) / c.B_m
                noise_dens[S] += I
        mask = b_uav > 0
        R_uav[mask] = b_uav[mask] * np.log2(
            1 + c.p_k * gain[mask] / (noise_dens[mask] * b_uav[mask]))  # (4)
        # --- tới HAPS
        horiz_h = np.linalg.norm(self.w - self.haps_xy, axis=1)
        d3h = np.sqrt(horiz_h ** 2 + c.H_h ** 2)
        gain_h = self._gain(d3h, horiz_h, c.H_h, c.alpha_h)
        mask = b_hap > 0
        R_hap[mask] = b_hap[mask] * np.log2(1 + c.p_k * gain_h[mask] / (c.N0 * b_hap[mask]))
        return R_uav, R_hap

    def _offload_cost(self, x, R, f):
        """(7)-(8): độ trễ truyền + tính toán và năng lượng truyền của phần x."""
        T = np.zeros(self.K)
        E = np.zeros(self.K)
        m = x > 0
        bits = x[m] * self.D[m]
        T[m] = bits / R[m] + bits * self.c[m] / f[m]
        E[m] = self.cfg.p_k * bits / R[m]
        return T, E

    def _move_users(self):
        """[GIẢ ĐỊNH] Mô hình di chuyển ngẫu nhiên: vận tốc giữ nguyên, đổi hướng
        với xác suất 0.1 mỗi slot, phản xạ tại biên."""
        c = self.cfg
        change = self.rng.random(self.K) < 0.1
        if change.any():
            self._new_velocity(change)
        self.w = self.w + self.w_dot * c.dt
        for d in range(2):
            low = self.w[:, d] < 0
            high = self.w[:, d] > c.L
            self.w[low, d] = -self.w[low, d]
            self.w[high, d] = 2 * c.L - self.w[high, d]
            self.w_dot[low | high, d] *= -1

    # ---------------------------------------------- tiện ích cho baseline luật
    def device_centroids(self):
        """Tâm của các thiết bị được liên kết với từng UAV (dùng cho Greedy centroid)."""
        hd = np.linalg.norm(self.w[:, None, :] - self.q[None, :, :], axis=2)
        m_k = np.argmin(hd, axis=1)
        cent = self.q.copy()
        for m in range(self.M):
            S = m_k == m
            if S.any():
                cent[m] = self.w[S].mean(axis=0)
        return cent
