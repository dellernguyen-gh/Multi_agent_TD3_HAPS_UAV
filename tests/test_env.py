"""Kiểm tra nhanh mô hình hệ thống:  python -m pytest -q   hoặc   python tests/test_env.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from haps_uav.config import make_env_config  # noqa: E402
from haps_uav.environment import HapsUavEnv  # noqa: E402
from haps_uav.algorithms.networks import Actor  # noqa: E402
from haps_uav.environment import mobility  # noqa: E402
from haps_uav.training.seeds import VAL_SEEDS, train_env_seed  # noqa: E402
from haps_uav.training.seeds import test_seeds as make_test_seeds  # noqa: E402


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
            _, r, done, info = env.step(rng.uniform(-1, 1, (env.M, 5)))
            assert np.all(env.q >= 0) and np.all(env.q <= cfg.L)            # (16)
            for i in range(env.M):                                          # (17)
                for j in range(i + 1, env.M):
                    assert np.linalg.norm(env.q[i] - env.q[j]) >= cfg.d_min - 1e-3
            assert np.isfinite(r) and 0 <= info["violation"] <= 1
        assert done
        assert np.all(env.e >= 0)                                           # (18)


def test_u_minus_one_keeps_covered_devices_local():
    """u = -1 -> ρ = 0 cho thiết bị trong vùng phủ; thiết bị ngoài vùng phủ dùng ρ_out, chỉ gửi HAPS."""
    cfg = make_env_config("nominal")
    env = HapsUavEnv(cfg)
    env.reset(2)
    a = np.zeros((3, 5))
    a[:, 2] = -1
    _, _, _, info = env.step(a)
    rho, eta = env.last_controls["rho"], env.last_controls["eta"]
    assert np.all((rho == 0) | (rho == cfg.rho_out))            # chỉ hai giá trị có thể
    assert np.all(eta[rho == cfg.rho_out] == 1.0)               # ngoài vùng phủ: toàn bộ lên HAPS
    assert info["offload_ratio"] <= cfg.rho_out + 1e-9


def test_seeds_never_overlap():
    """Seed huấn luyện không bao giờ trùng seed kiểm định/kiểm tra; seed 0–8 giữ nguyên như cũ."""
    assert train_env_seed(0, 0) == 1_000_000 and train_env_seed(8, 5) == 9_000_005
    held_out = set(VAL_SEEDS) | set(make_test_seeds(3, 100))
    for s in range(40):
        assert train_env_seed(s, 0) not in held_out and train_env_seed(s, 999) not in held_out
        assert train_env_seed(s, 0) // 1_000_000 not in (10, 20)
    assert len({train_env_seed(s, 0) for s in range(40)}) == 40


def test_stuck_uav_is_not_pushed():
    """UAV hết pin đứng yên; UAV còn pin tự né để giữ d_min."""
    cfg = make_env_config("nominal")
    q = np.array([[500.0, 500.0], [545.0, 500.0], [100.0, 100.0]])
    energy = np.array([0.0, cfg.E0_uav, cfg.E0_uav])
    dx = np.array([0.0, -1.0, 0.0])                             # UAV 2 bay sát UAV 1 (còn 20 m < d_min)
    q2, e2, _, e_fly = mobility.move_uavs(q, energy, dx, np.zeros(3), cfg, np.random.default_rng(0))
    assert np.allclose(q2[0], q[0]) and e_fly[0] == 0 and e2[0] == 0
    assert np.linalg.norm(q2[0] - q2[1]) >= cfg.d_min - 1e-3


if __name__ == "__main__":
    test_dimensions_match_paper()
    test_constraints_hold_for_random_actions()
    test_u_minus_one_keeps_covered_devices_local()
    test_seeds_never_overlap()
    test_stuck_uav_is_not_pushed()
    print("Tất cả kiểm tra đều đạt.")
