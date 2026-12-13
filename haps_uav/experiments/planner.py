"""Lập danh sách công việc huấn luyện và đánh giá cho các nhóm thí nghiệm đã chọn."""
from __future__ import annotations

import os

from ..config import scenario_slug
from .registry import (ABLATIONS, CHANNELS, DEVICE_K, ETACAP, HARD, LEARNED, NOMINAL, RULES,
                       SWARM, SWEEP_C, SWEEP_D)

ALL_EXPERIMENTS = ["main", "sweep", "swarm", "devices", "channel", "ablation", "etacap"]


def run_dir(root, scenario, method, seed):
    # Thư mục của một run: <root>/<kịch bản>/<phương pháp>/seed<k>
    return os.path.join(root, scenario_slug(scenario), method, f"seed{seed}")



def plan(exps, a):
    """Trả về (danh sách việc huấn luyện, danh sách việc đánh giá).

    Mỗi nhóm thí nghiệm (main, sweep, ...) được dịch thành các cặp
    'huấn luyện ở kịch bản A' + 'đánh giá ở kịch bản B'. Luật cố định không cần
    huấn luyện nên chỉ có việc đánh giá. Tham số a là đối số dòng lệnh."""
    trains, evals = [], []

    def add_train(scen, method, algo, seeds, env_over=None, agent_over=None):
        for s in seeds:
            trains.append({"algo": algo, "scenario": scen, "seed": s, "episodes": a.episodes,
                           "dir": run_dir(a.out, scen, method, s), "env_over": env_over or {},
                           "agent_over": agent_over or {}, "eval_every": a.eval_every,
                           "force": a.force, "verbose": a.verbose})

    def add_eval(exp, train_scen, eval_scen, method, seeds):
        if method in RULES:
            evals.append({"exp": exp, "train_scenario": "-", "eval_scenario": eval_scen,
                          "method": method, "test_eps": a.test_eps})
            return
        for s in seeds:
            evals.append({"exp": exp, "train_scenario": train_scen, "eval_scenario": eval_scen,
                          "method": method, "seed": s, "dir": run_dir(a.out, train_scen, method, s),
                          "test_eps": a.test_eps})

    # S: các seed cho thí nghiệm chính; SA: các seed cho thí nghiệm cắt bỏ
    S, SA = list(range(a.seeds)), list(range(a.seeds_ablation))
    for exp in exps:
        if exp == "main":
            for scen in (NOMINAL, HARD):
                for m in LEARNED:
                    add_train(scen, m, m, S)
                    add_eval(exp, scen, scen, m, S)
                for r in RULES:
                    add_eval(exp, "-", scen, r, S)
        elif exp == "sweep":
            for scen in SWEEP_D + SWEEP_C:
                for m in LEARNED:
                    add_train(scen, m, m, S)
                    add_eval(exp, scen, scen, m, S)
                for r in RULES:
                    add_eval(exp, "-", scen, r, S)
        elif exp == "swarm":
            for m in LEARNED:
                add_train(SWARM, m, m, S)
                add_eval(exp, SWARM, SWARM, m, S)
            for r in RULES:
                add_eval(exp, "-", SWARM, r, S)
        elif exp == "devices":
            for K in DEVICE_K:
                scen = f"nominal:K={K}"
                for m in LEARNED:
                    add_train(NOMINAL, m, m, S)       # cần mô hình danh định
                    add_eval(exp, NOMINAL, scen, m, S)
                for r in RULES:
                    add_eval(exp, "-", scen, r, S)
        elif exp == "channel":
            for scen in CHANNELS:
                for m in LEARNED:
                    add_train(NOMINAL, m, m, S)
                    add_eval(exp, NOMINAL, scen, m, S)
                for r in RULES:
                    add_eval(exp, "-", scen, r, S)
        elif exp in ("ablation", "etacap"):
            # Mỗi biến thể là MATD3 với một cơ chế bị tắt/thay đổi (Bảng 4, 5)
            variants = ABLATIONS if exp == "ablation" else ETACAP
            for scen in (NOMINAL, HARD):
                add_train(scen, "matd3", "matd3", SA)
                add_eval(exp, scen, scen, "matd3", SA)
                for name, (eo, ao) in variants.items():
                    add_train(scen, name, "matd3", SA, eo, ao)
                    add_eval(exp, scen, scen, name, SA)
    # bỏ trùng lặp công việc huấn luyện (vd. mô hình danh định dùng chung cho
    # nhóm devices và channel chỉ cần huấn luyện một lần)
    uniq = {}
    for t in trains:
        uniq.setdefault(t["dir"], t)
    return list(uniq.values()), evals
