"""Ba phương án theo luật cố định (rule-based) của bài báo.

Mỗi phương án giữ cố định (u_m, h_m, g_m) trong miền [-1, 1]:
  - Fixed position : UAV đứng yên,                  (u, h, g) = (0.35, -0.4, 0)
  - Greedy centroid: UAV bay về tâm các thiết bị của nó, (0.65, 0.25, 0)
  - HAPS-heavy     : UAV đứng yên, đẩy nhiều lên HAPS, (0.95, 1, 0.2)
"""
import numpy as np


class RulePolicy:
    PARAMS = {
        "fixed": (0.35, -0.4, 0.0, False),
        "centroid": (0.65, 0.25, 0.0, True),
        "haps_heavy": (0.95, 1.0, 0.2, False),
    }

    def __init__(self, name, env):
        if name not in self.PARAMS:
            raise ValueError(f"Luật không hợp lệ: {name}")
        self.name, self.env = name, env

    def act(self, obs, noise_std=0.0):
        u, h, g, move = self.PARAMS[self.name]
        env = self.env
        a = np.zeros((env.M, 5))
        a[:, 2], a[:, 3], a[:, 4] = u, h, g
        if move:
            step = env.cfg.V_max * env.cfg.dt
            a[:, :2] = np.clip((env.device_centroids() - env.q) / step, -1, 1)
        return a
