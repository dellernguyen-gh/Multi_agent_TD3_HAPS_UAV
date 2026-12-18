"""Chạy các phân tích mở rộng ngoài bài báo (cần chạy run_experiments.py --exp main trước).

    python run_analysis.py --workers 4
    python run_analysis.py --plots-only --lang en --out figures/analysis/en   # chỉ vẽ lại, chữ tiếng Anh

Sinh ra trong figures/analysis/:
  figA1_sensitivity.png        chi phí theo CPU UAV, băng thông HAPS, CPU thiết bị,
                               độ cao HAPS, vận tốc thiết bị (policy không huấn luyện lại)
  figA2_cost_decomposition.png J tách thành độ trễ / năng lượng / phạt trễ hạn
  figA3_latency_cdf.png        phân bố độ trễ từng nhiệm vụ
  figA4_policy_behaviour.png   quyết định ρ, η, g⁺ của MATD3 theo thời gian
và các bảng số liệu results/analysis_*.csv.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from haps_uav.analysis import (behaviour_summary, cost_decomposition, plot_behaviour,
                               plot_decomposition, plot_latency_cdf, plot_sensitivity,
                               run_sensitivity_job, sensitivity_jobs)
from haps_uav.visualization import load_results
from haps_uav.visualization.lang import set_lang


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures/analysis")
    p.add_argument("--test-eps", type=int, default=2, help="số episode mỗi seed kiểm tra")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--lang", default="vi", choices=["vi", "en"], help="ngôn ngữ chữ trên hình")
    p.add_argument("--plots-only", action="store_true",
                   help="chỉ vẽ lại hình: dùng lại results/analysis_*.csv, không ghi đè CSV")
    a = p.parse_args()
    set_lang(a.lang)
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.results, exist_ok=True)

    # 1) Độ nhạy tham số: chạy song song nhiều lượt đánh giá
    sens_csv = os.path.join(a.results, "analysis_sensitivity.csv")
    if a.plots_only:
        sens = pd.read_csv(sens_csv)
    else:
        jobs = sensitivity_jobs(a.runs, n_eps=a.test_eps)
        print(f"Độ nhạy tham số: {len(jobs)} lượt đánh giá trên {a.workers} tiến trình...")
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            rows = list(ex.map(run_sensitivity_job, jobs))
        sens = pd.DataFrame(rows)
        sens.to_csv(sens_csv, index=False)
    print("Đã vẽ", plot_sensitivity(sens, a.out))

    # 2) Phân rã chi phí từ kết quả nhóm main
    df = load_results(a.results)
    if not df.empty and "latency" in df:
        # Bỏ dòng trùng: nhóm ablation/etacap đánh giá lại đúng các run MATD3 của nhóm main
        sub = df[df.eval_scenario.isin(["nominal", "hard"])].drop_duplicates(
            subset=["train_scenario", "eval_scenario", "method", "seed"])
        dec = cost_decomposition(sub)
        if not a.plots_only:
            dec.to_csv(os.path.join(a.results, "analysis_decomposition.csv"), index=False)
        print("Đã vẽ", plot_decomposition(dec, a.out))

    # 3) Hành vi policy và phân bố độ trễ
    beh = behaviour_summary(a.runs, n_eps=a.test_eps)
    summary = []
    for (scen, m), v in beh.items():
        lat = v["latency"]
        summary.append({"scenario": scen, "method": m, "latency_mean": lat.mean(),
                        "latency_p50": pd.Series(lat).quantile(0.5), "latency_p95": pd.Series(lat).quantile(0.95),
                        "rho": v["slots"].rho.mean(), "eta": v["slots"].eta.mean(),
                        "g_plus": v["slots"].g_plus.mean(), "covered": v["slots"].covered.mean(),
                        "uav_energy_used_kJ": (v["battery"][0] - v["battery"][-1]).mean() / 1e3})
    if not a.plots_only:
        pd.DataFrame(summary).to_csv(os.path.join(a.results, "analysis_behaviour.csv"), index=False)
    print("Đã vẽ", plot_latency_cdf(beh, a.out))
    print("Đã vẽ", plot_behaviour(beh, a.out))


if __name__ == "__main__":
    main()
