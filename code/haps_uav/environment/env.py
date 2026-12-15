"""Môi trường HAPS hỗ trợ nhiều UAV làm máy chủ biên trên không.

Lớp HapsUavEnv chỉ điều phối một time slot; mỗi phần của mô hình nằm trong
một module riêng:
    tasks.py         sinh nhiệm vụ
    mobility.py      di chuyển UAV (có sửa ràng buộc) và thiết bị
    decision_map.py  hành động -> tỉ lệ offload, phân bổ CPU/băng thông
    channel.py       tốc độ truyền (nominal / LoS-NLoS / giao thoa)
    computation.py   độ trễ, năng lượng, chi phí J(t), phần thưởng r(t)
    observation.py   quan sát cục bộ của mỗi UAV

Giao diện kiểu Gym:  obs = env.reset(seed);  obs, reward, done, info = env.step(actions)
  obs: mảng (M, 37); actions: mảng (M, 5) trong [-1, 1]; reward: số thực dùng chung.
"""
from __future__ import annotations

import numpy as np

from ..config import EnvConfig
from . import channel, computation, decision_map, mobility, observation, tasks


class HapsUavEnv:
    ACT_DIM = 5

    def __init__(self, cfg: EnvConfig):
        self.cfg = cfg
        self.M, self.K = cfg.M, cfg.K
        self.obs_dim = observation.observation_dim(cfg)      # = 37 với N_o = 8 (Bảng 6)
        self.act_dim = self.ACT_DIM
        self.haps_xy = np.array([cfg.L / 2, cfg.L / 2])     # HAPS ở trên tâm vùng
        self.rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None):
        cfg = self.cfg
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self.q = mobility.initial_uav_positions(cfg, self.haps_xy)   # vị trí UAV
        self.e = np.full(self.M, cfg.E0_uav)                          # pin còn lại
        self.load_m = np.zeros(self.M)                              # tải slot trước tại UAV
        self.load_h = 0.0                                           # tải slot trước tại HAPS
        self.w = self.rng.uniform(0, cfg.L, size=(self.K, 2))         # vị trí thiết bị
        self.w_dot = mobility.random_velocities(self.K, cfg, self.rng)
        self.D, self.c, self.Tmax = tasks.generate_tasks(self.K, cfg, self.rng)
        return self._obs()

    def _obs(self):
        return observation.build_observations(self.q, self.e, self.load_m, self.load_h,
                                              self.w, self.D, self.Tmax, self.cfg)

    # ------------------------------------------------------------------- step
    def step(self, actions):
        cfg = self.cfg
        # 1) Hành động -> điều khiển vật lý (21)–(23)
        dx, dy, u_bar, h_bar, g_plus = decision_map.action_to_controls(actions, cfg)

        # 2) UAV di chuyển (1), (15)–(18); phục vụ ở vị trí mới
        self.q, self.e, n_rep, e_fly = mobility.move_uavs(self.q, self.e, dx, dy, cfg, self.rng)

        # 3) Liên kết thiết bị – UAV, chia tỉ lệ offload (24), (25), (2)
        hd, m_k, covered, N_m = decision_map.associate(self.w, self.q, cfg)
        rho, eta, x_loc, x_uav, x_hap = decision_map.offloading_split(u_bar, h_bar, m_k, covered, N_m, cfg)

        # 4) Phân bổ CPU và băng thông (26)
        f_uav, b_uav, f_hap, b_hap, uav_sets, S_h = decision_map.allocate_resources(
            m_k, covered, x_uav, x_hap, self.D, self.c, self.Tmax, g_plus, cfg)

        # 5) Tốc độ truyền (3)–(4)
        R_uav, R_hap = channel.uplink_rates(self.w, self.haps_xy, hd, m_k, uav_sets,
                                            b_uav, b_hap, cfg, self.rng)

        # 6) Độ trễ và năng lượng (5)–(9): ba phần chạy song song
        T_loc, E_loc = computation.local_cost(x_loc, self.D, self.c, cfg)
        T_uav, E_uav = computation.offload_cost(x_uav, R_uav, f_uav, self.D, self.c, cfg)
        T_hap, E_hap = computation.offload_cost(x_hap, R_hap, f_hap, self.D, self.c, cfg)
        T_k = np.maximum.reduce([T_loc, T_uav, T_hap])
        E_k = E_loc + E_uav + E_hap

        # 7) Chi phí (10) và phần thưởng chung (27)
        J, v_k = computation.slot_cost(T_k, E_k, self.Tmax, cfg)
        n_idle = int(np.sum((N_m == 0) & (u_bar > cfg.u_idle)))
        reward = computation.shared_reward(J, e_fly.sum(), n_rep, n_idle, self.M, cfg)

        # Lưu lại chi tiết của slot để phục vụ phân tích (không ảnh hưởng mô phỏng)
        self.last_latency = T_k                                   # độ trễ từng thiết bị (s)
        self.last_controls = {"u_bar": u_bar, "h_bar": h_bar, "g_plus": g_plus,
                              "rho": rho, "eta": eta}

        # 8) Tải của slot này -> quan sát slot sau
        self.load_m = np.array([len(S) for S in uav_sets], dtype=np.float64)
        self.load_h = float(len(S_h))

        info = {
            "cost": J,                                # J(t) – chỉ số đánh giá chính
            "latency": float(T_k.mean()),             # độ trễ trung bình (s)
            "energy": float(E_k.mean()),              # năng lượng thiết bị trung bình (J)
            "violation": float(v_k.mean()),           # tỉ lệ trễ hạn
            "projections": float(n_rep),              # số lần chiếu/sửa vị trí
            "fly_energy": float(e_fly.sum()),         # năng lượng bay (J)
            "offload_ratio": float(rho.mean()),
            "haps_share": float(eta.mean()),
            "covered": float(covered.mean()),
            "idle": float(n_idle),
        }

        # 9) Thiết bị di chuyển, sinh nhiệm vụ mới
        self.w, self.w_dot = mobility.move_users(self.w, self.w_dot, cfg, self.rng)
        self.D, self.c, self.Tmax = tasks.generate_tasks(self.K, cfg, self.rng)
        self.t += 1
        return self._obs(), float(reward), self.t >= cfg.T, info

    # ---------------------------------------------- tiện ích cho luật Greedy centroid
    def device_centroids(self):
        """Tâm các thiết bị gần mỗi UAV nhất (UAV không có thiết bị giữ nguyên vị trí)."""
        _, m_k, _, _ = decision_map.associate(self.w, self.q, self.cfg)
        cent = self.q.copy()
        for m in range(self.M):
            S = m_k == m
            if S.any():
                cent[m] = self.w[S].mean(axis=0)
        return cent
