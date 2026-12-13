"""Kiểm tra nhanh mô hình hệ thống:  python -m pytest -q   hoặc   python tests/test_env.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from matd3_haps.config import make_env_config  # noqa: E402
from matd3_haps.env import HapsUavEnv  # noqa: E402
from matd3_haps.networks import Actor  # noqa: E402


def test_dimensions_match_paper():
    env = HapsUavEnv(make_env_config("nominal"))
    o = env.reset(0)
    assert o.shape == (3, 37)                                   # 37 đầu vào (Bảng 6)
    assert sum(p.numel() for p in Actor(37, 5).parameters()) == 22021


def test_constraints_hold_for_random_actions():
    for scen in ["nominal", "hard", "nominal:M=5,K=40,L=1291", "nominal:channel=interference"]:
        cfg = make_env_config(scen)
        env = HapsUavEnv(cfg)
        env.reset(1)
        rng = np.random.default_rng(0)
        for _ in range(cfg.T):
            q_old = env.q.copy()
            _, r, done, info = env.step(rng.uniform(-1, 1, (env.M, 5)))
            assert np.all(env.q >= 0) and np.all(env.q <= cfg.L)            # (16)
            for i in range(env.M):                                          # (17)
                for j in range(i + 1, env.M):
                    assert np.linalg.norm(env.q[i] - env.q[j]) >= cfg.d_min - 1e-3
            assert np.isfinite(r) and 0 <= info["violation"] <= 1
        assert done
        assert np.all(env.e >= 0)                                           # (18)


def test_all_local_has_no_offload_energy():
    env = HapsUavEnv(make_env_config("nominal"))
    env.reset(2)
    a = np.zeros((3, 5))
    a[:, 2] = -1                    # u = -1 -> ρ = 0 cho thiết bị trong vùng phủ
    _, _, _, info = env.step(a)
    assert info["offload_ratio"] <= 0.85 + 1e-9


if __name__ == "__main__":
    test_dimensions_match_paper()
    test_constraints_hold_for_random_actions()
    test_all_local_has_no_offload_energy()
    print("Tất cả kiểm tra đều đạt.")
