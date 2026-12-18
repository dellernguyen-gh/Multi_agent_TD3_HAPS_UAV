"""Vòng lặp huấn luyện chung cho MATD3, MADDPG và MAPPO.

Mỗi episode: khám phá với nhiễu giảm dần, lưu chỉ số vào metrics.csv; mỗi
`eval_every` episode chạy kiểm định không nhiễu và giữ checkpoint tốt nhất (best.pt).
"""
from __future__ import annotations

import csv
import dataclasses
import json
import os
import time

import numpy as np
import torch

from ..algorithms import build_agent_config, make_agent
from ..config import make_env_config
from ..environment import HapsUavEnv
from .evaluator import evaluate
from .seeds import VAL_SEEDS, train_env_seed


def train(algo, scenario="nominal", seed=0, episodes=1000, out_dir="runs/tmp",
          lr=None, env_over=None, agent_over=None, eval_every=25, verbose=True):
    """Huấn luyện một thuật toán học trên một kịch bản. Lưu:
       out_dir/config.json, metrics.csv (từng episode), val.csv, best.pt, final.pt"""
    torch.set_num_threads(1)
    os.makedirs(out_dir, exist_ok=True)
    env_cfg = make_env_config(scenario, **(env_over or {}))
    agent_cfg = build_agent_config(algo, lr, **(agent_over or {}))
    # Bộ nhớ không bao giờ vượt quá tổng số bước => cấp phát vừa đủ (tiết kiệm RAM,
    # hành vi giống hệt bộ nhớ 3e5)
    agent_cfg.buffer_size = min(agent_cfg.buffer_size, episodes * env_cfg.T)
    env = HapsUavEnv(env_cfg)
    agent = make_agent(algo, env, agent_cfg, seed)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({"algo": algo, "scenario": scenario, "seed": seed, "episodes": episodes,
                   "env": dataclasses.asdict(env_cfg), "agent": dataclasses.asdict(agent_cfg),
                   "env_over": env_over or {}, "agent_over": agent_over or {}}, f, indent=2)

    fields = ["episode", "reward", "cost", "latency", "energy", "violation",
              "projections", "noise", "time_s"]
    mf = open(os.path.join(out_dir, "metrics.csv"), "w", newline="")
    mw = csv.DictWriter(mf, fieldnames=fields)
    mw.writeheader()
    vf = open(os.path.join(out_dir, "val.csv"), "w", newline="")
    vw = csv.DictWriter(vf, fieldnames=["episode", "val_cost"])
    vw.writeheader()

    try:
        best = _train_loop(algo, scenario, seed, episodes, out_dir, env, env_cfg, agent, agent_cfg,
                           eval_every, verbose, mw, mf, vw, vf)
    finally:              # luôn đóng file nhật ký, kể cả khi bị lỗi hoặc ngắt giữa chừng
        mf.close()
        vf.close()
    torch.save(agent.state_dict(), os.path.join(out_dir, "final.pt"))
    return best


def _train_loop(algo, scenario, seed, episodes, out_dir, env, env_cfg, agent, agent_cfg,
                eval_every, verbose, mw, mf, vw, vf):
    """Các episode huấn luyện; trả về chi phí kiểm định tốt nhất."""
    best = np.inf
    steps = 0
    for ep in range(episodes):
        t0 = time.time()
        # Nhiễu khám phá giảm tuyến tính từ expl_noise_start xuống expl_noise_end
        frac = ep / max(1, episodes - 1)
        noise = agent_cfg.expl_noise_start + (agent_cfg.expl_noise_end - agent_cfg.expl_noise_start) * frac
        # Mỗi episode một seed môi trường riêng (tái lập được, khác seed kiểm định)
        o = env.reset(seed=train_env_seed(seed, ep))
        done = False
        tot = {"reward": 0.0, "cost": 0.0, "latency": 0.0, "energy": 0.0,
               "violation": 0.0, "projections": 0.0}
        while not done:
            # Chọn hành động: MAPPO lấy mẫu từ chính sách Gauss; MATD3/MADDPG
            # hành động ngẫu nhiên đều trong giai đoạn warmup, sau đó actor + nhiễu
            if algo == "mappo":
                a = agent.act(o, stochastic=True)
            elif steps < agent_cfg.warmup_steps:
                a = agent.random_action()
            else:
                a = agent.act(o, noise)
            o2, r, done, info = env.step(a)
            # Lưu chuyển tiếp rồi cập nhật mạng (MAPPO chỉ thực sự cập nhật khi
            # đã gom đủ rollout_episodes episode)
            agent.store(o, a, r, o2, float(done))
            for _ in range(agent_cfg.updates_per_step if algo != "mappo" else 1):
                agent.update()
            o = o2
            steps += 1
            tot["reward"] += r
            for k in ("cost", "latency", "energy", "violation", "projections"):
                tot[k] += info[k]
        row = {"episode": ep + 1, "reward": tot["reward"], "noise": noise,
               "time_s": time.time() - t0}
        for k in ("cost", "latency", "energy", "violation", "projections"):
            row[k] = tot[k] / env_cfg.T
        mw.writerow(row)
        mf.flush()

        # Kiểm định không nhiễu mỗi eval_every episode, giữ checkpoint tốt nhất
        if (ep + 1) % eval_every == 0 or ep == episodes - 1:
            val = evaluate(agent, env_cfg, VAL_SEEDS)["cost"]
            vw.writerow({"episode": ep + 1, "val_cost": val})
            vf.flush()
            if val < best:
                best = val
                torch.save(agent.state_dict(), os.path.join(out_dir, "best.pt"))
            if verbose:
                print(f"[{algo} | {scenario} | seed {seed}] ep {ep + 1}/{episodes} "
                      f"reward {row['reward']:.2f} cost {row['cost']:.3f} "
                      f"val_cost {val:.3f} (best {best:.3f}) {row['time_s']:.1f}s/ep", flush=True)
    return best

