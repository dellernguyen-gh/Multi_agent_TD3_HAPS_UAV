"""Bộ nhớ phát lại (replay buffer) cho MATD3 / MADDPG.

Hai thuật toán off-policy học từ các chuyển tiếp (o, a, r, o', d) đã thu thập,
lấy mẫu ngẫu nhiên đều để phá vỡ tương quan giữa các bước liên tiếp.
Bộ nhớ là mảng vòng: khi đầy, mẫu mới ghi đè mẫu cũ nhất.
"""
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity, M, obs_dim, act_dim, seed=0):
        # ptr: vị trí ghi tiếp theo; size: số mẫu hợp lệ hiện có (≤ capacity)
        self.cap, self.ptr, self.size = capacity, 0, 0
        # Lưu quan sát/hành động của cả M UAV trong cùng một hàng vì critic
        # tập trung cần (o_1..o_M, a_1..a_M) của cùng một thời điểm.
        self.o = np.zeros((capacity, M, obs_dim), np.float32)    # quan sát o(t)
        self.a = np.zeros((capacity, M, act_dim), np.float32)    # hành động a(t)
        self.r = np.zeros((capacity, 1), np.float32)             # phần thưởng chung r(t)
        self.o2 = np.zeros((capacity, M, obs_dim), np.float32)   # quan sát kế tiếp o(t+1)
        self.d = np.zeros((capacity, 1), np.float32)             # 1 nếu là slot cuối episode
        self.rng = np.random.default_rng(seed)

    def add(self, o, a, r, o2, d):
        """Ghi một chuyển tiếp vào vị trí ptr rồi tiến ptr theo vòng."""
        i = self.ptr
        self.o[i], self.a[i], self.r[i], self.o2[i], self.d[i] = o, a, r, o2, d
        self.ptr = (i + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, n):
        """Lấy ngẫu nhiên (có hoàn lại) n chuyển tiếp trong số mẫu đã có."""
        idx = self.rng.integers(0, self.size, n)
        return self.o[idx], self.a[idx], self.r[idx], self.o2[idx], self.d[idx]
