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
Những run đã có final.pt sẽ được bỏ qua (chạy tiếp được nếu bị ngắt); dùng --force để chạy lại.
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from haps_uav.experiments import ALL_EXPERIMENTS, job_eval, job_train, plan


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
    exps = ALL_EXPERIMENTS if "all" in a.exp else a.exp

    trains, evals = plan(exps, a)
    print(f"Thí nghiệm: {exps} | {a.episodes} episode | {a.seeds} seed | {len(trains)} run huấn luyện, "
          f"{len(evals)} lượt đánh giá | {a.workers} tiến trình")
    t0 = time.time()
    failed = []          # một run lỗi không làm dừng các run khác; liệt kê lại ở cuối
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(job_train, t): t for t in trains}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                msg = f.result()
            except Exception as err:  # noqa: BLE001 – ghi lại rồi chạy tiếp
                msg = f"LỖI {futs[f]['dir']}: {type(err).__name__}: {err}"
                failed.append(msg)
            print(f"[huấn luyện {i}/{len(futs)}] {msg}  ({(time.time() - t0) / 60:.1f} phút)", flush=True)
        # Run huấn luyện lỗi không có final.pt nên job_eval tự bỏ qua
        rows = []
        futs = {ex.submit(job_eval, e): e for e in evals}
        for f in as_completed(futs):
            try:
                rows += f.result()
            except Exception as err:  # noqa: BLE001
                e = futs[f]
                msg = (f"LỖI đánh giá {e['method']} @ {e['eval_scenario']} "
                       f"(seed {e.get('seed', '-')}): {type(err).__name__}: {err}")
                failed.append(msg)
                print(msg, flush=True)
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
    if failed:
        print(f"\n{len(failed)} công việc bị lỗi (chạy lại đúng lệnh này để thử lại):")
        for msg in failed:
            print("  " + msg)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
