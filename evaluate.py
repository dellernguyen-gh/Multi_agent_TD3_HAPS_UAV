"""Đánh giá một mô hình đã huấn luyện hoặc một phương án luật cố định.

Ví dụ:
    python evaluate.py --run runs/nominal/matd3/seed0
    python evaluate.py --run runs/nominal/matd3/seed0 --scenario "nominal:channel=los"
    python evaluate.py --run runs/nominal/matd3/seed0 --scenario "nominal:K=40"
    python evaluate.py --rule centroid --scenario hard
"""
import argparse

from haps_uav.algorithms import RulePolicy
from haps_uav.config import make_env_config
from haps_uav.environment import HapsUavEnv
from haps_uav.training import evaluate, load_policy, test_seeds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="thư mục run đã huấn luyện")
    g.add_argument("--rule", choices=list(RulePolicy.PARAMS))
    p.add_argument("--scenario", default=None, help="kịch bản đánh giá (mặc định = kịch bản huấn luyện)")
    p.add_argument("--which", default="best", choices=["best", "final"])
    a = p.parse_args()

    if a.run:
        pol, env_cfg = load_policy(a.run, a.scenario, a.which)
    else:
        env_cfg = make_env_config(a.scenario or "nominal")
        pol = RulePolicy(a.rule, HapsUavEnv(env_cfg))
    res = evaluate(pol, env_cfg, test_seeds())
    if a.scenario:
        shown = a.scenario
    else:
        shown = "(như lúc huấn luyện)" if a.run else "nominal"
    print(f"Kịch bản: {shown}")
    for k, v in res.items():
        print(f"  {k:12s}: {v:.4f}")


if __name__ == "__main__":
    main()
