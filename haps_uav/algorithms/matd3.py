"""MATD3 (Multi-Agent Twin Delayed DDPG) – và MADDPG như trường hợp đặc biệt.

Huấn luyện tập trung, thực thi phi tập trung (CTDE):
  - Mỗi UAV m có actor μ_m(o_m; θ_m) chỉ nhìn quan sát cục bộ.
  - Mỗi UAV m có hai critic tập trung Q_{m,1}, Q_{m,2}(o, a) nhìn quan sát và
    hành động của mọi UAV.

Ba cơ chế của TD3 (có thể tắt riêng từng cái cho Bảng 4):
  1. twin_critics     – lấy min của hai critic đích (clipped double-Q), (28)
  2. target_smoothing – cộng nhiễu cắt ε ~ clip(N(0, σ²), -c, c) vào hành động đích
  3. delayed_updates  – cập nhật actor và mạng đích mỗi n_d lần cập nhật critic
Tắt cả ba = MADDPG.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F

from .replay_buffer import ReplayBuffer
from ..config import AgentConfig
from .networks import Actor, Critic


class MATD3:
    def __init__(self, M, obs_dim, act_dim, cfg: AgentConfig, seed=0, device="cpu"):
        self.M, self.obs_dim, self.act_dim, self.cfg = M, obs_dim, act_dim, cfg
        self.dev = torch.device(device)
        torch.manual_seed(seed)
        # Kích thước đầu vào critic: quan sát chung (M·37) + hành động chung (M·5)
        jo, ja = M * obs_dim, M * act_dim
        # TD3 dùng hai critic cho mỗi UAV; MADDPG (twin_critics=False) chỉ một
        n_critics = 2 if cfg.twin_critics else 1
        self.actors = [Actor(obs_dim, act_dim, cfg.actor_hidden).to(self.dev) for _ in range(M)]
        self.critics = [[Critic(jo, ja, cfg.critic_hidden).to(self.dev) for _ in range(n_critics)]
                        for _ in range(M)]
        # Mạng đích (target) khởi tạo bằng bản sao, sau đó bám chậm theo mạng chính
        self.actors_t = [copy.deepcopy(a) for a in self.actors]
        self.critics_t = [[copy.deepcopy(c) for c in cs] for cs in self.critics]
        self.opt_a = [torch.optim.Adam(a.parameters(), lr=cfg.lr) for a in self.actors]
        # Một bộ tối ưu chung cho cả hai critic của cùng một UAV
        self.opt_c = [torch.optim.Adam([p for c in cs for p in c.parameters()], lr=cfg.lr)
                      for cs in self.critics]
        self.buffer = ReplayBuffer(cfg.buffer_size, M, obs_dim, act_dim, seed)
        self.rng = np.random.default_rng(seed + 12345)
        self.n_updates = 0          # đếm số lần cập nhật critic (dùng cho cập nhật trễ)

    # ----------------------------------------------------------- hành động
    @torch.no_grad()
    def act(self, obs, noise_std=0.0):
        """Thực thi phi tập trung: actor m chỉ nhận quan sát cục bộ o_m.
        Khi huấn luyện cộng nhiễu Gauss để khám phá, rồi cắt về [-1, 1]."""
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.dev)
        a = torch.stack([self.actors[m](o[m]) for m in range(self.M)]).cpu().numpy()
        if noise_std > 0:
            a = a + self.rng.normal(0, noise_std, a.shape)
        return np.clip(a, -1, 1)

    def random_action(self):
        # Dùng trong giai đoạn khởi động (warmup) để làm đầy bộ nhớ phát lại
        return self.rng.uniform(-1, 1, (self.M, self.act_dim))

    def store(self, o, a, r, o2, d):
        self.buffer.add(o, a, r, o2, d)

    # ----------------------------------------------------------- cập nhật
    def update(self):
        cfg = self.cfg
        # Chưa đủ dữ liệu thì chưa học
        if self.buffer.size < max(cfg.batch_size, cfg.warmup_steps):
            return {}
        o, a, r, o2, d = (torch.as_tensor(x, device=self.dev)
                          for x in self.buffer.sample(cfg.batch_size))
        B = o.shape[0]
        # Ghép quan sát/hành động của mọi UAV thành vector chung cho critic
        jo, jo2, ja = o.reshape(B, -1), o2.reshape(B, -1), a.reshape(B, -1)

        # Hành động đích (có thể làm mượt) của mọi UAV
        with torch.no_grad():
            a2 = []
            for j in range(self.M):
                aj = self.actors_t[j](o2[:, j])
                if cfg.target_smoothing:
                    eps = (torch.randn_like(aj) * cfg.policy_noise).clamp(-cfg.noise_clip, cfg.noise_clip)
                    aj = (aj + eps).clamp(-1, 1)
                a2.append(aj)
            ja2 = torch.cat(a2, dim=1)

        self.n_updates += 1
        do_actor = (not cfg.delayed_updates) or (self.n_updates % cfg.policy_delay == 0)
        logs = {"critic_loss": 0.0}
        for m in range(self.M):
            # ---- Critic: y = r + γ(1-d) min_l Q'_{m,l}(o', â')      (28)
            with torch.no_grad():
                q_t = torch.min(torch.stack([c(jo2, ja2) for c in self.critics_t[m]]), dim=0).values
                y = r + cfg.gamma * (1 - d) * q_t
            loss_c = sum(F.mse_loss(c(jo, ja), y) for c in self.critics[m])
            self.opt_c[m].zero_grad()
            loss_c.backward()
            self.opt_c[m].step()
            logs["critic_loss"] += loss_c.item() / self.M

            # ---- Actor: tăng Q_{m,1} theo hành động của chính mình,
            #      hành động của UAV khác giữ nguyên như trong mẫu
            if do_actor:
                a_new = a.clone()
                a_new[:, m] = self.actors[m](o[:, m])
                loss_a = -self.critics[m][0](jo, a_new.reshape(B, -1)).mean()
                self.opt_a[m].zero_grad()
                loss_a.backward()
                self.opt_a[m].step()

        if do_actor:   # cập nhật mềm mạng đích với hệ số τ
            for m in range(self.M):
                self._soft(self.actors[m], self.actors_t[m])
                for c, ct in zip(self.critics[m], self.critics_t[m]):
                    self._soft(c, ct)
        return logs

    @torch.no_grad()
    def _soft(self, net, target):
        """Cập nhật mềm: θ' ← τθ + (1-τ)θ', giúp giá trị đích thay đổi chậm, ổn định."""
        tau = self.cfg.tau
        for p, pt in zip(net.parameters(), target.parameters()):
            pt.mul_(1 - tau).add_(tau * p)

    # ----------------------------------------------------------- lưu / tải
    def state_dict(self):
        return {"actors": [a.state_dict() for a in self.actors]}

    def load_state_dict(self, sd):
        for a, s in zip(self.actors, sd["actors"]):
            a.load_state_dict(s)
