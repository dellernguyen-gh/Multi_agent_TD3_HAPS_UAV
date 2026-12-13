"""Vòng lặp huấn luyện và đánh giá dùng chung cho mọi thuật toán."""
from __future__ import annotations

import csv
import dataclasses
import json
import os
import time

import numpy as np
import torch

from .agents.mappo import MAPPO
from .agents.matd3 import MATD3
from .agents.rules import RulePolicy
from .config import AgentConfig, algo_defaults, make_env_config
from .env import HapsUavEnv

LEARNED = ("matd3", "maddpg", "mappo")
RULES = ("fixed", "centroid", "haps_heavy")

# ---- Quy ước hạt giống (seed) để huấn luyện / kiểm định / kiểm tra tách biệt
def train_env_seed(run_seed, episode):
    return 1_000_000 * (run_seed + 1) + episode

VAL_SEEDS = [10_000_000 + i for i in range(3)]                 # 3 seed kiểm định


def test_seeds(n_seeds=3, n_episodes=5):                       # 3 seed x 5 episode
    return [20_000_000 + 100 * i + j for i in range(n_seeds) for j in range(n_episodes)]


# ---------------------------------------------------------------- tạo agent
def make_agent(algo, env, agent_cfg: AgentConfig, seed=0):
    if algo in ("matd3", "maddpg"):
        return MATD3(env.M, env.obs_dim, env.act_dim, agent_cfg, seed)
    if algo == "mappo":
        return MAPPO(env.M, env.obs_dim, env.act_dim, agent_cfg, seed)
    if algo in RULES:
        return RulePolicy(algo, env)
    raise ValueError(algo)


def build_agent_config(algo, lr=None, **over):
    kw = algo_defaults(algo) if algo in LEARNED else {"algo": algo}
    if lr is not None:
        kw["lr"] = lr
    kw.update(over)
    return AgentConfig(**kw)


# ---------------------------------------------------------------- đánh giá
def evaluate(policy, env_cfg, seeds):
    """Chạy policy không nhiễu trên các seed; trả về trung bình các chỉ số mỗi slot."""
    env = HapsUavEnv(env_cfg)
    if isinstance(policy, RulePolicy):
        policy.env = env
    keys = ("cost", "latency", "energy", "violation", "projections", "fly_energy", "reward")
    acc = {k: [] for k in keys}
    for s in seeds:
        o = env.reset(seed=s)
        done = False
        ep = {k: 0.0 for k in keys}
        while not done:
            a = policy.act(o, 0.0)
            o, r, done, info = env.step(a)
            for k in keys[:-1]:
                ep[k] += info[k]
            ep["reward"] += r
        for k in keys:
            acc[k].append(ep[k] / env_cfg.T if k != "reward" else ep[k])
    return {k: float(np.mean(v)) for k, v in acc.items()}


# ---------------------------------------------------------------- huấn luyện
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

    best = np.inf
    steps = 0
    for ep in range(episodes):
        t0 = time.time()
        frac = ep / max(1, episodes - 1)
        noise = agent_cfg.expl_noise_start + (agent_cfg.expl_noise_end - agent_cfg.expl_noise_start) * frac
        o = env.reset(seed=train_env_seed(seed, ep))
        done = False
        tot = {"reward": 0.0, "cost": 0.0, "latency": 0.0, "energy": 0.0,
               "violation": 0.0, "projections": 0.0}
        while not done:
            if algo == "mappo":
                a = agent.act(o, stochastic=True)
            elif steps < agent_cfg.warmup_steps:
                a = agent.random_action()
            else:
                a = agent.act(o, noise)
            o2, r, done, info = env.step(a)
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
    torch.save(agent.state_dict(), os.path.join(out_dir, "final.pt"))
    mf.close()
    vf.close()
    return best


def load_policy(run_dir, eval_scenario=None, which="best", env_over=None):
    """Tải actor đã huấn luyện. eval_scenario có thể khác kịch bản huấn luyện
    (ví dụ đánh giá trên biến thể kênh hoặc số thiết bị K khác)."""
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    scen = eval_scenario or cfg["scenario"]
    over = dict(cfg.get("env_over", {}))
    over.update(env_over or {})
    env_cfg = make_env_config(scen, **over)
    env = HapsUavEnv(env_cfg)
    agent_cfg = AgentConfig(**{k: tuple(v) if isinstance(v, list) else v
                               for k, v in cfg["agent"].items()})
    agent = make_agent(cfg["algo"], env, agent_cfg, cfg["seed"])
    agent.load_state_dict(torch.load(os.path.join(run_dir, f"{which}.pt"), weights_only=False))
    return agent, env_cfg
