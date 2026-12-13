"""Chạy toàn bộ thí nghiệm của bài báo (huấn luyện + đánh giá), song song nhiều tiến trình.

Các nhóm thí nghiệm (--exp):
  main     : MATD3, MADDPG, MAPPO trên tải danh định và tải khó (Hình 3, Hình 4c M=3)
  sweep    : quét kích thước nhiệm vụ D và mật độ chu kỳ c từ tải khó (Hình 4a, 4b)
  swarm    : 5 UAV, 40 thiết bị, vùng 1291 m (Hình 4c, Bảng 6)
  devices  : đánh giá mô hình K=20 với K = 10, 30, 40 (Hình 4d) – không huấn luyện thêm
  channel  : đánh giá mô hình danh định trên các biến thể kênh (Bảng 3)
  ablation : cắt bỏ từng thành phần của MATD3 (Bảng 4)
  etacap   : thay đổi giới hạn η_max (Bảng 5)
  all      : tất cả các nhóm trên

Chế độ (--preset):
  quick : 60 episode, 1 seed – để thử nhanh (vài chục phút cho 'main')
  full  : như bài báo – 1000 episode, 5 seed (3 seed cho ablation/etacap). Rất lâu!

Ví dụ:
  python run_experiments.py --exp main --preset quick --workers 4
  python run_experiments.py --exp all --preset full --workers 8
  python run_experiments.py --exp main --episodes 300 --seeds 3 --workers 6
Sau đó vẽ hình:  python plot_results.py
Những run đã có best.pt sẽ được bỏ qua (chạy tiếp được nếu bị ngắt); dùng --force để chạy lại.
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from matd3_haps.config import scenario_slug

LEARNED = ["matd3", "maddpg", "mappo"]
RULES = ["fixed", "centroid", "haps_heavy"]

NOMINAL, HARD = "nominal", "hard"
SWEEP_D = ["hard:D=0.4", "hard:D=0.8"]                      # + hard (D=1.2)
SWEEP_C = ["hard:c=600", "hard:c=800", "hard:c=1000", "hard:c=1200"]   # + hard (c=1400)
SWARM = "nominal:M=5,K=40,L=1291"
DEVICE_K = [10, 30, 40]
CHANNELS = ["nominal:channel=los", "nominal:channel=interference", "nominal:B_h=3e6"]

# Biến thể MATD3 cho Bảng 4 và 5: tên -> (env_over, agent_over)
ABLATIONS = {
    "matd3_no_twin": ({}, {"twin_critics": False}),
    "matd3_no_smooth": ({}, {"target_smoothing": False}),
    "matd3_no_delay": ({}, {"delayed_updates": False}),
    "matd3_no_overload": ({"omega1": 0.0}, {}),
    "matd3_fixed_exp": ({"fixed_exponent": True}, {}),
    "matd3_equal_split": ({"equal_split": True}, {}),
    "matd3_reward_J": ({"lambda_F": 0.0, "lambda_C": 0.0, "lambda_I": 0.0}, {}),
    "matd3_no_repair_pen": ({"lambda_C": 0.0}, {}),
}
ETACAP = {"matd3_eta0.6": ({"eta_max": 0.6}, {}), "matd3_eta1.0": ({"eta_max": 1.0}, {})}


def run_dir(root, scenario, method, seed):
    return os.path.join(root, scenario_slug(scenario), method, f"seed{seed}")


# ------------------------------------------------------------ công việc con
def job_train(spec):
    from matd3_haps.runner import train
    d = spec["dir"]
    if os.path.exists(os.path.join(d, "best.pt")) and not spec["force"]:
        return f"bỏ qua (đã có): {d}"
    t = time.time()
    train(spec["algo"], spec["scenario"], spec["seed"], spec["episodes"], d,
          env_over=spec["env_over"], agent_over=spec["agent_over"],
          eval_every=spec["eval_every"], verbose=spec["verbose"])
    return f"xong {d} trong {(time.time() - t) / 60:.1f} phút"


def job_eval(spec):
    """Đánh giá một run (hoặc một luật) trên một kịch bản. Trả về danh sách dòng kết quả."""
    from matd3_haps.agents.rules import RulePolicy
    from matd3_haps.config import make_env_config
    from matd3_haps.env import HapsUavEnv
    from matd3_haps.runner import evaluate, load_policy, test_seeds
    rows = []
    base = {"experiment": spec["exp"], "train_scenario": spec["train_scenario"],
            "eval_scenario": spec["eval_scenario"], "method": spec["method"]}
    if spec["method"] in RULES:
        env_cfg = make_env_config(spec["eval_scenario"])
        pol = RulePolicy(spec["method"], HapsUavEnv(env_cfg))
        # với luật: độ lệch chuẩn tính qua 3 seed kiểm tra
        for i in range(3):
            seeds = [s for s in test_seeds(3, spec["test_eps"]) if (s // 100) % 100 == i]
            rows.append({**base, "seed": i, **evaluate(pol, env_cfg, seeds)})
    else:
        if not os.path.exists(os.path.join(spec["dir"], "best.pt")):
            return []
        pol, env_cfg = load_policy(spec["dir"], spec["eval_scenario"])
        res = evaluate(pol, env_cfg, test_seeds(3, spec["test_eps"]))
        rows.append({**base, "seed": spec["seed"], **res})
    return rows


# ------------------------------------------------------------ lập kế hoạch
def plan(exps, a):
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
            variants = ABLATIONS if exp == "ablation" else ETACAP
            for scen in (NOMINAL, HARD):
                add_train(scen, "matd3", "matd3", SA)
                add_eval(exp, scen, scen, "matd3", SA)
                for name, (eo, ao) in variants.items():
                    add_train(scen, name, "matd3", SA, eo, ao)
                    add_eval(exp, scen, scen, name, SA)
    # bỏ trùng lặp công việc huấn luyện
    uniq = {}
    for t in trains:
        uniq.setdefault(t["dir"], t)
    return list(uniq.values()), evals


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp", nargs="+", default=["main"],
                   choices=["main", "sweep", "swarm", "devices", "channel", "ablation", "etacap", "all"])
    p.add_argument("--preset", default="quick", choices=["quick", "full"])
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--seeds", type=int, default=None, help="số seed huấn luyện cho so sánh chính")
    p.add_argument("--seeds-ablation", type=int, default=None)
    p.add_argument("--test-eps", type=int, default=None, help="số episode kiểm tra mỗi seed kiểm tra (bài báo: 5)")
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--out", default="runs")
    p.add_argument("--results", default="results")
    p.add_argument("--force", action="store_true")
    p.add_argument("--verbose", action="store_true", help="in tiến độ của từng run")
    a = p.parse_args()

    preset = {"quick": dict(episodes=60, seeds=1, seeds_ablation=1, test_eps=2, eval_every=10),
              "full": dict(episodes=1000, seeds=5, seeds_ablation=3, test_eps=5, eval_every=25)}[a.preset]
    for k, v in preset.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    exps = ["main", "sweep", "swarm", "devices", "channel", "ablation", "etacap"] if "all" in a.exp else a.exp

    trains, evals = plan(exps, a)
    print(f"Thí nghiệm: {exps} | {a.episodes} episode | {a.seeds} seed | {len(trains)} run huấn luyện, "
          f"{len(evals)} lượt đánh giá | {a.workers} tiến trình")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(job_train, t) for t in trains]
        for i, f in enumerate(as_completed(futs), 1):
            print(f"[huấn luyện {i}/{len(futs)}] {f.result()}  ({(time.time() - t0) / 60:.1f} phút)", flush=True)
        rows = []
        futs = [ex.submit(job_eval, e) for e in evals]
        for f in as_completed(futs):
            rows += f.result()
    os.makedirs(a.results, exist_ok=True)
    for exp in exps:
        sub = [r for r in rows if r["experiment"] == exp]
        if not sub:
            continue
        path = os.path.join(a.results, f"{exp}.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sub[0].keys()))
            w.writeheader()
            w.writerows(sorted(sub, key=lambda r: (r["eval_scenario"], r["method"], r["seed"])))
        print(f"Đã ghi {path} ({len(sub)} dòng)")
    print(f"Tổng thời gian: {(time.time() - t0) / 60:.1f} phút. Tiếp theo: python plot_results.py")


if __name__ == "__main__":
    main()
