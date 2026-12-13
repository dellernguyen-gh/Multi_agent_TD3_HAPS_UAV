"""MAPPO (Multi-Agent PPO) – baseline on-policy.

Theo bài báo: mỗi UAV một actor Gaussian, một hàm giá trị tập trung dùng chung
V(o) trên quan sát chung, cập nhật PPO cắt (clip 0.2), GAE λ = 0.95,
10 epoch cho mỗi lượt thu thập 5 episode.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..config import AgentConfig
from .networks import mlp


class GaussianActor(nn.Module):
    """Chính sách ngẫu nhiên π(a|o) = N(μ(o), diag(σ²)): μ do mạng MLP sinh ra,
    log σ là tham số học được, không phụ thuộc quan sát."""

    def __init__(self, obs_dim, act_dim, hidden, init_log_std):
        super().__init__()
        self.mu = mlp(obs_dim, hidden, act_dim, nn.Tanh())
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    def dist(self, o):
        return torch.distributions.Normal(self.mu(o), self.log_std.exp())


class MAPPO:
    def __init__(self, M, obs_dim, act_dim, cfg: AgentConfig, seed=0, device="cpu"):
        self.M, self.obs_dim, self.act_dim, self.cfg = M, obs_dim, act_dim, cfg
        self.dev = torch.device(device)
        torch.manual_seed(seed)
        self.actors = [GaussianActor(obs_dim, act_dim, cfg.actor_hidden, cfg.ppo_init_log_std).to(self.dev)
                       for _ in range(M)]
        # Hàm giá trị tập trung V(o_1..o_M): chỉ dùng khi huấn luyện (CTDE)
        self.value = mlp(M * obs_dim, cfg.critic_hidden, 1).to(self.dev)
        params = [p for a in self.actors for p in a.parameters()] + list(self.value.parameters())
        self.opt = torch.optim.Adam(params, lr=cfg.lr)
        self.rng = np.random.default_rng(seed + 999)
        self.reset_rollout()
        self._last_raw = None

    def reset_rollout(self):
        # PPO là on-policy: dữ liệu chỉ dùng cho đúng một lượt cập nhật rồi bỏ
        self.ro = {k: [] for k in ("o", "a", "logp", "r", "d", "v")}
        self.episodes_in_rollout = 0

    # ------------------------------------------------------------ hành động
    @torch.no_grad()
    def act(self, obs, noise_std=0.0, stochastic=False):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.dev)
        if not stochastic:                       # đánh giá: dùng trung bình
            return np.stack([self.actors[m].mu(o[m]).cpu().numpy() for m in range(self.M)])
        raw, logp = [], []
        for m in range(self.M):
            dist = self.actors[m].dist(o[m])
            x = dist.sample()
            raw.append(x)
            logp.append(dist.log_prob(x).sum())
        raw = torch.stack(raw)
        self._last_raw = raw.cpu().numpy()
        self._last_logp = torch.stack(logp).cpu().numpy()
        self._last_v = self.value(o.reshape(-1)).item()
        return np.clip(self._last_raw, -1, 1)    # môi trường nhận hành động đã cắt

    def store(self, o, a, r, o2, d):
        self.ro["o"].append(o)
        self.ro["a"].append(self._last_raw)      # lưu mẫu chưa cắt để tính log-prob
        self.ro["logp"].append(self._last_logp)
        self.ro["r"].append(r)
        self.ro["d"].append(d)
        self.ro["v"].append(self._last_v)
        if d:
            self.episodes_in_rollout += 1

    # ------------------------------------------------------------ cập nhật
    def update(self):
        cfg = self.cfg
        if self.episodes_in_rollout < cfg.rollout_episodes:
            return {}
        o = torch.as_tensor(np.array(self.ro["o"]), dtype=torch.float32, device=self.dev)
        a = torch.as_tensor(np.array(self.ro["a"]), dtype=torch.float32, device=self.dev)
        logp_old = torch.as_tensor(np.array(self.ro["logp"]), dtype=torch.float32, device=self.dev)
        r = np.array(self.ro["r"], dtype=np.float64)
        d = np.array(self.ro["d"], dtype=np.float64)
        v = np.array(self.ro["v"], dtype=np.float64)
        N = len(r)
        # GAE: Â_t = Σ_l (γλ)^l δ_{t+l}, với δ_t = r_t + γV(o_{t+1}) - V(o_t).
        # Tính ngược từ cuối về đầu; λ cân bằng giữa độ lệch và phương sai.
        # GAE (episode kết thúc ở slot cuối nên giá trị sau đó = 0)
        adv = np.zeros(N)
        last = 0.0
        for t in reversed(range(N)):
            v_next = 0.0 if d[t] else v[t + 1]
            delta = r[t] + cfg.gamma * v_next - v[t]
            last = delta + cfg.gamma * cfg.gae_lambda * (1 - d[t]) * last
            adv[t] = last
        # Mục tiêu cho hàm giá trị: return ước lượng = lợi thế + giá trị cũ
        ret = torch.as_tensor(adv + v, dtype=torch.float32, device=self.dev)
        # Chuẩn hóa lợi thế (trung bình 0, độ lệch chuẩn 1) để bước cập nhật ổn định
        adv = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8), dtype=torch.float32, device=self.dev)

        mb = N // cfg.ppo_minibatches
        for _ in range(cfg.ppo_epochs):
            perm = torch.as_tensor(self.rng.permutation(N), device=self.dev)
            for s in range(0, N, mb):
                idx = perm[s:s + mb]
                loss_pi = 0.0
                ent = 0.0
                for m in range(self.M):
                    dist = self.actors[m].dist(o[idx, m])
                    lp = dist.log_prob(a[idx, m]).sum(-1)
                    # Tỉ số xác suất r = π_new(a|o) / π_old(a|o)
                    ratio = torch.exp(lp - logp_old[idx, m])
                    s1 = ratio * adv[idx]
                    # Mục tiêu cắt của PPO: min(r·Â, clip(r, 1-ε, 1+ε)·Â)
                    # ngăn chính sách mới đi quá xa chính sách cũ
                    s2 = ratio.clamp(1 - cfg.ppo_clip, 1 + cfg.ppo_clip) * adv[idx]
                    loss_pi = loss_pi - torch.min(s1, s2).mean()
                    ent = ent + dist.entropy().sum(-1).mean()
                v_pred = self.value(o[idx].reshape(len(idx), -1)).squeeze(-1)
                loss_v = ((v_pred - ret[idx]) ** 2).mean()
                # Tổng mất mát: chính sách + hệ số·giá trị - hệ số·entropy (khuyến khích khám phá)
                loss = loss_pi + cfg.ppo_value_coef * loss_v - cfg.ppo_entropy_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([p for g in self.opt.param_groups for p in g["params"]],
                                         cfg.ppo_max_grad_norm)
                self.opt.step()
        self.reset_rollout()
        return {"value_loss": loss_v.item()}

    def state_dict(self):
        return {"actors": [a.state_dict() for a in self.actors], "value": self.value.state_dict()}

    def load_state_dict(self, sd):
        for a, s in zip(self.actors, sd["actors"]):
            a.load_state_dict(s)
        if "value" in sd:
            self.value.load_state_dict(sd["value"])
