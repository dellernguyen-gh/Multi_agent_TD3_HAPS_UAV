"""Bảng kết quả dạng Markdown: so sánh chính, Bảng 3, 4, 5, 6."""
from __future__ import annotations

import glob
import os
import time

import numpy as np
import pandas as pd

from ..config import scenario_slug
from .data import agg, welch_pvalue
from .style import ABL_LABEL, LABEL, METHODS


def tables(df, runs, out):
    lines = ["# Kết quả mô phỏng", "",
             f"Sinh tự động bởi plot_results.py lúc {time.strftime('%Y-%m-%d %H:%M')}. "
             "Chi phí J là trung bình mỗi slot (càng thấp càng tốt), trung bình qua các seed kiểm tra "
             "và seed huấn luyện; ± là độ lệch chuẩn qua seed.", ""]
    if df.empty:
        lines.append("_Chưa có kết quả trong results/. Hãy chạy run_experiments.py trước._")
    else:
        # --- Bảng so sánh chính
        lines += ["## So sánh chính (tải danh định và tải khó, M = 3, K = 20)", "",
                  "| Phương pháp | Danh định | MATD3 thấp hơn | p (Welch) | Tải khó | MATD3 thấp hơn | p (Welch) |",
                  "|---|---|---|---|---|---|---|"]
        for m in METHODS:
            row = [LABEL[m]]
            for s in ["nominal", "hard"]:
                mu, sd, k = agg(df, s, m)
                ref, _, _ = agg(df, s, "matd3")
                if k == 0:
                    row += ["–", "–", "–"]
                    continue
                diff = "" if m == "matd3" else f"{100 * (mu - ref) / mu:+.1f}%"
                p = welch_pvalue(df, s, "matd3", m) if m != "matd3" else np.nan
                row += [f"{mu:.3f} ± {sd:.3f}", diff, "" if np.isnan(p) else f"{p:.3f}"]
            lines.append("| " + " | ".join(row) + " |")
        lines += ["", "Chênh lệch = (J_phương_pháp − J_MATD3) / J_phương_pháp. "
                  "p < 0.05 nghĩa là khác biệt có ý nghĩa thống kê (cần ≥ 2 seed).",
                  "Lưu ý: với MATD3/MADDPG/MAPPO, ± là độ lệch chuẩn qua các seed huấn luyện; "
                  "với luật cố định (không huấn luyện), ± là độ lệch chuẩn qua 3 seed kiểm tra, "
                  "nên hai loại ± không so sánh trực tiếp với nhau.", ""]

        # --- Bảng 3: biến thể kênh
        ch = [("LoS/NLoS", "nominal:channel=los"), ("Giao thoa", "nominal:channel=interference"),
              ("HAPS 3 MHz", "nominal:B_h=3e6")]
        if df.eval_scenario.isin([s for _, s in ch]).any():
            lines += ["## Bảng 3. Chi phí dưới các biến thể kênh (mô hình huấn luyện với kênh danh định)", "",
                      "| Kênh | " + " | ".join(LABEL[m] for m in METHODS) + " |",
                      "|---" * (len(METHODS) + 1) + "|"]
            for name, s in ch:
                vals = [agg(df, s, m)[0] for m in METHODS]
                lines.append(f"| {name} | " + " | ".join("–" if np.isnan(v) else f"{v:.3f}" for v in vals) + " |")
            lines.append("")

        # --- Bảng 4, 5: cắt bỏ
        for exp, title in [("ablation", "## Bảng 4. MATD3 khi bỏ hoặc thay một thành phần"),
                           ("etacap", "## Bảng 5. MATD3 khi thay đổi giới hạn η_max")]:
            sub = df[df.experiment == exp]
            if sub.empty:
                continue
            lines += [title, "", "| Biến thể | Tải danh định | Tải khó | Số lần chiếu/slot (danh định) |",
                      "|---|---|---|---|"]
            for m in [x for x in ABL_LABEL if x in set(sub.method)]:
                n = agg(sub, "nominal", m)
                h = agg(sub, "hard", m)
                pr = agg(sub, "nominal", m, "projections")
                f = lambda v: "–" if np.isnan(v[0]) else f"{v[0]:.3f}"
                lines.append(f"| {ABL_LABEL[m]} | {f(n)} | {f(h)} | {f(pr)} |")
            lines.append("")

        # --- Bảng 6: mở rộng quy mô
        lines += _table6(df, runs)

    with open(os.path.join(out, "tables.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _table6(df, runs):
    import torch
    from ..algorithms.networks import Actor
    rows = []
    for M, K, scen in [(3, 20, "nominal"), (5, 40, "nominal:M=5,K=40,L=1291")]:
        actor = Actor(37, 5)
        o = torch.zeros(37)
        with torch.no_grad():
            for _ in range(100):
                actor(o)
            t = time.perf_counter()
            for _ in range(2000):
                actor(o)
        inf_ms = (time.perf_counter() - t) / 2000 * 1e3
        files = glob.glob(os.path.join(runs, scenario_slug(scen), "matd3", "seed*", "metrics.csv"))
        tr = np.mean([pd.read_csv(f).time_s.iloc[-20:].mean() for f in files]) if files else np.nan
        pr = agg(df, scen, "matd3", "projections")[0]
        rows.append((M, K, inf_ms, M * (4 * 8 + 11), tr, pr))
    n_params = sum(p.numel() for p in Actor(37, 5).parameters())
    out = [f"## Bảng 6. Mở rộng MATD3 từ 3 lên 5 UAV (actor: {n_params:,} tham số, 37 đầu vào)", "",
           "| Đại lượng (M, K) | " + " | ".join(f"{r[0]}, {r[1]}" for r in rows) + " |", "|---|---|---|"]
    names = ["Thời gian suy luận mỗi quyết định (ms)", "Số giá trị gửi về trainer mỗi slot",
             "Thời gian huấn luyện mỗi episode (s)", "Số lần chiếu mỗi slot"]
    for i, nm in enumerate(names):
        vals = [r[2 + i] for r in rows]
        fmt = ["{:.3f}", "{:.0f}", "{:.2f}", "{:.2f}"][i]
        out.append(f"| {nm} | " + " | ".join("–" if np.isnan(v) else fmt.format(v) for v in vals) + " |")
    return out + [""]
