"""Phân tích hành vi của policy và phân rã chi phí (mở rộng ngoài bài báo).

Bài báo chỉ báo cáo chi phí tổng J. Module này trả lời thêm hai câu hỏi:
  1. Chi phí J đến từ đâu? Tách J thành ba phần: độ trễ, năng lượng, phạt trễ hạn.
  2. Policy học được đã quyết định gì? Ghi lại tỉ lệ offload ρ, tỉ lệ HAPS η, số mũ
     ưu tiên CPU g⁺, pin UAV và phân bố độ trễ của từng nhiệm vụ.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..algorithms import RulePolicy
from ..config import make_env_config
from ..environment import HapsUavEnv
from ..training import load_policy, test_seeds


def cost_decomposition(df: pd.DataFrame, cfg=None) -> pd.DataFrame:
    """Tách J = α·T/T0 + β·E/E0 + γ·v từ các cột latency, energy, violation của results/*.csv.

    Vì J là trung bình tuyến tính của ba số hạng nên ba phần cộng lại đúng bằng J.
    """
    cfg = cfg or make_env_config("nominal")
    out = df.copy()
    out["J_latency"] = cfg.w_alpha * out["latency"] / cfg.T0
    out["J_energy"] = cfg.w_beta * out["energy"] / cfg.E0
    out["J_deadline"] = cfg.w_gamma * out["violation"]
    return out


def record_episode(policy, env_cfg, seed):
    """Chạy một episode không nhiễu và ghi lại chi tiết từng slot.

    Trả về (bảng theo slot, mảng độ trễ của mọi nhiệm vụ, quỹ đạo pin UAV).
    """
    env = HapsUavEnv(env_cfg)
    if isinstance(policy, RulePolicy):
        policy.env = env
    o = env.reset(seed=seed)
    rows, lat, battery = [], [], [env.e.copy()]
    done = False
    while not done:
        o, r, done, info = env.step(policy.act(o, 0.0))
        c = env.last_controls
        rows.append({"t": env.t, "cost": info["cost"], "rho": float(np.mean(c["rho"])),
                     "eta": float(np.mean(c["eta"])), "g_plus": float(np.mean(c["g_plus"])),
                     "covered": info["covered"], "violation": info["violation"]})
        lat.append(env.last_latency.copy())
        battery.append(env.e.copy())
    return pd.DataFrame(rows), np.concatenate(lat), np.array(battery)


def behaviour_summary(runs_root, scenarios=("nominal", "hard"), n_eps=2):
    """Ghi hành vi của MATD3 (seed 0) và các luật trên các seed kiểm tra.

    Trả về dict: (kịch bản, phương pháp) -> {"slots": DataFrame, "latency": mảng, "battery": mảng}.
    """
    import os
    out = {}
    for scen in scenarios:
        cfg = make_env_config(scen)
        methods = {}
        d = os.path.join(runs_root, scen, "matd3", "seed0")
        if os.path.exists(os.path.join(d, "best.pt")):
            methods["matd3"] = load_policy(d)[0]
        for r in RulePolicy.PARAMS:
            methods[r] = RulePolicy(r, HapsUavEnv(cfg))
        for m, pol in methods.items():
            slots, lats, bats = [], [], []
            for s in test_seeds(3, n_eps):
                sl, la, ba = record_episode(pol, cfg, s)
                slots.append(sl)
                lats.append(la)
                bats.append(ba)
            out[(scen, m)] = {"slots": pd.concat(slots), "latency": np.concatenate(lats),
                              "battery": np.mean(bats, axis=0)}
    return out
