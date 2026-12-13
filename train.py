"""Huấn luyện MỘT thuật toán trên MỘT kịch bản.

Ví dụ:
    python train.py --algo matd3 --scenario nominal --episodes 1000 --seed 0
    python train.py --algo mappo --scenario hard --episodes 300
    python train.py --algo matd3 --scenario "hard:D=0.8" --episodes 500
    python train.py --algo matd3 --env omega1=0 --tag matd3_no_overload
    python train.py --algo matd3 --agent twin_critics=false --tag matd3_no_twin

Kết quả lưu ở runs/<kịch_bản>/<tag>/seed<seed>/ (metrics.csv, val.csv, best.pt ...)
"""
import argparse
import os

from matd3_haps.config import scenario_slug
from matd3_haps.runner import evaluate, load_policy, test_seeds, train


def kv_list(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = int(v) if v.isdigit() else float(v)
            except ValueError:
                out[k] = v
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", default="matd3", choices=["matd3", "maddpg", "mappo"])
    p.add_argument("--scenario", default="nominal")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=None, help="mặc định: tốc độ học bài báo chọn")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--env", nargs="*", help="ghi đè tham số môi trường, vd omega1=0 eta_max=0.6")
    p.add_argument("--agent", nargs="*", help="ghi đè tham số agent, vd twin_critics=false")
    p.add_argument("--tag", default=None, help="tên thư mục phương pháp (mặc định = algo)")
    p.add_argument("--out", default="runs")
    a = p.parse_args()

    tag = a.tag or a.algo
    run_dir = os.path.join(a.out, scenario_slug(a.scenario), tag, f"seed{a.seed}")
    train(a.algo, a.scenario, a.seed, a.episodes, run_dir, lr=a.lr,
          env_over=kv_list(a.env), agent_over=kv_list(a.agent), eval_every=a.eval_every)
    pol, env_cfg = load_policy(run_dir)
    res = evaluate(pol, env_cfg, test_seeds())
    print("\n=== Kết quả kiểm tra (3 seed x 5 episode, checkpoint tốt nhất) ===")
    for k, v in res.items():
        print(f"  {k:12s}: {v:.4f}")
    print(f"Đã lưu tại: {run_dir}")


if __name__ == "__main__":
    main()
