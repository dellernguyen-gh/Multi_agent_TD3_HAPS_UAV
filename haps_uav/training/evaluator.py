"""Đánh giá policy (không nhiễu) và tải mô hình đã huấn luyện."""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from ..algorithms import RulePolicy, make_agent
from ..config import AgentConfig, make_env_config
from ..environment import HapsUavEnv

METRICS = ("cost", "latency", "energy", "violation", "projections", "fly_energy")


def evaluate(policy, env_cfg, seeds):
    """Chạy policy trên các seed; trả về trung bình mỗi slot của các chỉ số (reward: tổng/episode)."""
    env = HapsUavEnv(env_cfg)
    if isinstance(policy, RulePolicy):
        policy.env = env
    acc = {k: [] for k in METRICS + ("reward",)}
    for s in seeds:
        o = env.reset(seed=s)
        done = False
        ep = dict.fromkeys(acc, 0.0)
        while not done:
            o, r, done, info = env.step(policy.act(o, 0.0))
            for k in METRICS:
                ep[k] += info[k]
            ep["reward"] += r
        for k in METRICS:
            acc[k].append(ep[k] / env_cfg.T)
        acc["reward"].append(ep["reward"])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def is_trained(run_dir):
    """Run đã huấn luyện đủ số episode chưa.

    best.pt được lưu ngay trong lúc huấn luyện nên run bị ngắt giữa chừng cũng có;
    chỉ final.pt (ghi ở cuối hàm train) mới cho biết run đã chạy xong. Khi đánh giá
    vẫn tải best.pt như bài báo."""
    return (os.path.exists(os.path.join(run_dir, "final.pt"))
            and os.path.exists(os.path.join(run_dir, "best.pt")))


def load_policy(run_dir, eval_scenario=None, which="best", env_over=None):
    """Tải actor đã huấn luyện từ run_dir. eval_scenario có thể khác kịch bản huấn luyện
    (ví dụ biến thể kênh hoặc số thiết bị K khác). Trả về (policy, env_cfg)."""
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    over = dict(cfg.get("env_over", {}))
    over.update(env_over or {})
    env_cfg = make_env_config(eval_scenario or cfg["scenario"], **over)
    env = HapsUavEnv(env_cfg)
    agent_cfg = AgentConfig(**{k: tuple(v) if isinstance(v, list) else v
                               for k, v in cfg["agent"].items()})
    agent = make_agent(cfg["algo"], env, agent_cfg, cfg["seed"])
    agent.load_state_dict(torch.load(os.path.join(run_dir, f"{which}.pt"), weights_only=False))
    return agent, env_cfg
