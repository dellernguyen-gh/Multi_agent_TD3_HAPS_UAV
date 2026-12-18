"""Vẽ các hình và lập các bảng kết quả từ thư mục runs/ và results/.

    python plot_results.py                      # đọc runs/ và results/, ghi vào figures/
    python plot_results.py --runs runs --results results --out figures
    python plot_results.py --lang en --out figures/en   # chữ tiếng Anh (cho bài IEEE)

Sinh ra (chỉ những gì đã có dữ liệu):
  figures/fig3_training.png      – Hình 3: phần thưởng và chi phí theo episode
  figures/fig4_cost.png          – Hình 4: chi phí theo D, c, số UAV, số thiết bị
  figures/fig5_trajectory.png    – minh hoạ quỹ đạo UAV của MATD3 trong một episode
  figures/tables.md              – Bảng so sánh chính, Bảng 3, 4, 5, 6 (định dạng Markdown)
"""
import argparse
import os

from haps_uav.visualization import fig3, fig4, fig5, load_results, tables
from haps_uav.visualization.lang import set_lang


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    p.add_argument("--lang", default="vi", choices=["vi", "en"], help="ngôn ngữ chữ trên hình")
    a = p.parse_args()
    set_lang(a.lang)
    os.makedirs(a.out, exist_ok=True)
    df = load_results(a.results)
    for name, ok in [("fig3_training.png", fig3(a.runs, df, a.out)),
                     ("fig4_cost.png", fig4(df, a.out)),
                     ("fig5_trajectory.png", fig5(a.runs, a.out))]:
        print(("Đã vẽ " if ok else "Bỏ qua (chưa có dữ liệu) ") + os.path.join(a.out, name))
    tables(df, a.runs, a.out)
    print("Đã ghi", os.path.join(a.out, "tables.md"))


if __name__ == "__main__":
    main()
