"""Mạng nơ-ron dùng chung cho các thuật toán."""
import torch
import torch.nn as nn


def mlp(inp, hidden, out, out_act=None):
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, out))
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Actor phi tập trung μ_m(o_m): quan sát cục bộ -> hành động trong [-1, 1]^5.
    Với 37 đầu vào và 2 x 128 nơ-ron ẩn có đúng 22.021 tham số (Bảng 6)."""

    def __init__(self, obs_dim, act_dim, hidden=(128, 128)):
        super().__init__()
        self.net = mlp(obs_dim, hidden, act_dim, nn.Tanh())

    def forward(self, o):
        return self.net(o)


class Critic(nn.Module):
    """Critic tập trung Q_m(o, a): nhận quan sát và hành động chung của mọi UAV."""

    def __init__(self, joint_obs_dim, joint_act_dim, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(joint_obs_dim + joint_act_dim, hidden, 1)

    def forward(self, o, a):
        return self.net(torch.cat([o, a], dim=-1))
