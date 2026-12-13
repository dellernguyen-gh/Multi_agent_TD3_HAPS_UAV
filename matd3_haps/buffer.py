"""Bộ nhớ phát lại (replay buffer) cho MATD3 / MADDPG."""
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity, M, obs_dim, act_dim, seed=0):
        self.cap, self.ptr, self.size = capacity, 0, 0
        self.o = np.zeros((capacity, M, obs_dim), np.float32)
        self.a = np.zeros((capacity, M, act_dim), np.float32)
        self.r = np.zeros((capacity, 1), np.float32)
        self.o2 = np.zeros((capacity, M, obs_dim), np.float32)
        self.d = np.zeros((capacity, 1), np.float32)
        self.rng = np.random.default_rng(seed)

    def add(self, o, a, r, o2, d):
        i = self.ptr
        self.o[i], self.a[i], self.r[i], self.o2[i], self.d[i] = o, a, r, o2, d
        self.ptr = (i + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, n):
        idx = self.rng.integers(0, self.size, n)
        return self.o[idx], self.a[idx], self.r[idx], self.o2[idx], self.d[idx]
