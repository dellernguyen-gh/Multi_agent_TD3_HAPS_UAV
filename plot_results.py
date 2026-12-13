"""Vẽ các hình và lập các bảng kết quả từ thư mục runs/ và results/.

    python plot_results.py                      # đọc runs/ và results/, ghi vào figures/
    python plot_results.py --runs runs --results results --out figures

Sinh ra (chỉ những gì đã có dữ liệu):
  figures/fig3_training.png      – Hình 3: phần thưởng và chi phí theo episode
  figures/fig4_cost.png          – Hình 4: chi phí theo D, c, số UAV, số thiết bị
  figures/fig5_trajectory.png    – minh hoạ quỹ đạo UAV của MATD3 trong một episode
  figures/tables.md              – Bảng so sánh chính, Bảng 3, 4, 5, 6 (định dạng Markdown)
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Bảng màu phân loại cố định (đã kiểm tra an toàn mù màu), kèm marker khác nhau
# để không phụ thuộc vào màu sắc.
METHODS = ["matd3", "maddpg", "mappo", "fixed", "centroid", "haps_heavy"]
LABEL = {"matd3": "MATD3 (đề xuất)", "maddpg": "MADDPG", "mappo": "MAPPO",
         "fixed": "Fixed position", "centroid": "Greedy centroid", "haps_heavy": "HAPS-heavy"}
COLOR = {"matd3": "#257de0", "maddpg": "#f47230", "mappo": "#00b894",
         "fixed": "#f2a600", "centroid": "#ee7fac", "haps_heavy": "#008a17"}
MARKER = {"matd3": "o", "maddpg": "s", "mappo": "^", "fixed": "D", "centroid": "v", "haps_heavy": "P"}
ABL_LABEL = {
    "matd3": "MATD3 (đầy đủ)", "matd3_no_twin": "Bỏ twin critics",
    "matd3_no_smooth": "Bỏ làm mượt hành động đích", "matd3_no_delay": "Bỏ cập nhật trễ",
    "matd3_no_overload": "Bỏ số hạng quá tải (ω1 = 0)", "matd3_fixed_exp": "Số mũ cố định (g+ ≡ 1)",
    "matd3_equal_split": "Chia đều tài nguyên", "matd3_reward_J": "Phần thưởng chỉ −J(t)",
    "matd3_no_repair_pen": "Bỏ phạt sửa vị trí (λC = 0)",
    "matd3_eta0.6": "η_max = 0.6", "matd3_eta1.0": "η_max = 1 (không giới hạn)",
}

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333",
    "xtick.color": "#555555", "ytick.color": "#555555", "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load_results(results_dir):
    files = glob.glob(os.path.join(results_dir, "*.csv"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def agg(df, scen, method, col="cost"):
    s = df[(df.eval_scenario == scen) & (df.method == method)][col]
    return (s.mean(), s.std(ddof=1) if len(s) > 1 else 0.0, len(s)) if len(s) else (np.nan, np.nan, 0)


# ------------------------------------------------------------------ Hình 3
def fig3(runs, df, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    any_data = False
    for m in ["matd3", "maddpg", "mappo"]:
        files = sorted(glob.glob(os.path.join(runs, "nominal", m, "seed*", "metrics.csv")))
        if not files:
            continue
        any_data = True
        curves = [pd.read_csv(f) for f in files]
        n = min(len(c) for c in curves)
        for ax, col in zip(axes, ["reward", "cost"]):
            Y = np.stack([c[col].values[:n] for c in curves])
            Y = pd.DataFrame(Y.T).rolling(20, min_periods=1).mean().values.T   # TB 20 episode
            mu, sd = Y.mean(0), Y.std(0)
            x = np.arange(1, n + 1)
            ax.plot(x, mu, color=COLOR[m], lw=2, label=f"{LABEL[m]} ({len(files)} seed)")
            if len(files) > 1:
                ax.fill_between(x, mu - sd, mu + sd, color=COLOR[m], alpha=0.18, lw=0)
    if not any_data:
        plt.close(fig)
        return False
    if not df.empty:      # đường ngang: chi phí của các luật cố định
        for r in ["fixed", "centroid", "haps_heavy"]:
            mu, _, k = agg(df, "nominal", r)
            if k:
                axes[1].axhline(mu, color=COLOR[r], lw=1.5, ls="--", label=f"{LABEL[r]} (luật)")
    axes[0].set(title="(a) Phần thưởng mỗi episode", xlabel="Episode", ylabel="Tổng phần thưởng")
    axes[1].set(title="(b) Chi phí hệ thống J (TB mỗi slot)", xlabel="Episode", ylabel="Chi phí J")
    axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle("Hình 3. Quá trình huấn luyện (tải danh định, M = 3, K = 20; TB trượt 20 episode)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_training.png"))
    plt.close(fig)
    return True


# ------------------------------------------------------------------ Hình 4
def _line_panel(ax, df, xs, scens, xlabel, title):
    ok = False
    for m in METHODS:
        mu, sd = [], []
        for s in scens:
            a, b, k = agg(df, s, m)
            mu.append(a)
            sd.append(b)
        mu, sd = np.array(mu), np.array(sd)
        if np.all(np.isnan(mu)):
            continue
        ok = True
        ax.errorbar(xs, mu, yerr=sd, color=COLOR[m], marker=MARKER[m], ms=7, lw=2, capsize=3,
                    label=LABEL[m], markeredgecolor="white", markeredgewidth=1)
    ax.set(xlabel=xlabel, ylabel="Chi phí hệ thống J", title=title)
    return ok


def fig4(df, out):
    if df.empty:
        return False
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    ok = []
    ok.append(_line_panel(axes[0], df, [0.4, 0.8, 1.2], ["hard:D=0.4", "hard:D=0.8", "hard"],
                          "Kích thước nhiệm vụ D (Mbit)", "(a) Theo kích thước nhiệm vụ"))
    ok.append(_line_panel(axes[1], df, [600, 800, 1000, 1200, 1400],
                          ["hard:c=600", "hard:c=800", "hard:c=1000", "hard:c=1200", "hard"],
                          "Mật độ chu kỳ c (chu kỳ/bit)", "(b) Theo mật độ chu kỳ"))
    # (c) số UAV: cột nhóm
    ax = axes[2]
    groups = [("M=3, K=20", "nominal"), ("M=5, K=40", "nominal:M=5,K=40,L=1291")]
    w = 0.13
    okc = False
    for i, m in enumerate(METHODS):
        vals = [agg(df, s, m) for _, s in groups]
        mu = [v[0] for v in vals]
        if all(np.isnan(mu)):
            continue
        okc = True
        x = np.arange(len(groups)) + (i - 2.5) * w
        ax.bar(x, mu, width=w * 0.9, yerr=[v[1] for v in vals], color=COLOR[m], label=LABEL[m],
               capsize=2, error_kw={"lw": 1})
    ax.set_xticks(range(len(groups)), [g for g, _ in groups])
    ax.set(ylabel="Chi phí hệ thống J", title="(c) Theo số UAV (tải danh định)")
    ok.append(okc)
    ok.append(_line_panel(axes[3], df, [10, 20, 30, 40],
                          ["nominal:K=10", "nominal", "nominal:K=30", "nominal:K=40"],
                          "Số thiết bị K", "(d) Theo số thiết bị (huấn luyện với K = 20)"))
    if not any(ok):
        plt.close(fig)
        return False
    h, l = [], []
    for a in axes:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Hình 4. Chi phí hệ thống theo tham số nhiệm vụ, số UAV và số thiết bị "
                 "(thanh lỗi = độ lệch chuẩn qua các seed)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_cost.png"))
    plt.close(fig)
    return True


# ------------------------------------------------------------------ Hình 5
def fig5(runs, out):
    from matd3_haps.env import HapsUavEnv
    from matd3_haps.runner import load_policy, test_seeds
    d = os.path.join(runs, "nominal", "matd3", "seed0")
    if not os.path.exists(os.path.join(d, "best.pt")):
        return False
    pol, cfg = load_policy(d)
    env = HapsUavEnv(cfg)
    o = env.reset(seed=test_seeds()[0])
    w0 = env.w.copy()
    path = [env.q.copy()]
    done = False
    while not done:
        o, _, done, _ = env.step(pol.act(o))
        path.append(env.q.copy())
    path = np.array(path)
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    ax.scatter(w0[:, 0], w0[:, 1], s=18, color="#9c9c9c", label="Thiết bị (đầu episode)", zorder=2)
    ax.scatter(env.w[:, 0], env.w[:, 1], s=18, facecolor="none", edgecolor="#555555",
               label="Thiết bị (cuối episode)", zorder=2)
    uav_cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    for m in range(env.M):
        c = uav_cols[m % len(uav_cols)]
        ax.plot(path[:, m, 0], path[:, m, 1], color=c, lw=2, label=f"UAV {m + 1}", zorder=3)
        ax.scatter(*path[0, m], marker="o", s=60, color=c, edgecolor="white", zorder=4)
        ax.scatter(*path[-1, m], marker="X", s=90, color=c, edgecolor="white", zorder=4)
        ax.add_patch(plt.Circle(path[-1, m], cfg.coverage, color=c, fill=False, ls=":", lw=1))
    ax.scatter(*env.haps_xy, marker="*", s=220, color="#333333", label="HAPS (hình chiếu)", zorder=5)
    ax.set(xlim=(0, cfg.L), ylim=(0, cfg.L), xlabel="x (m)", ylabel="y (m)", aspect="equal",
           title="Quỹ đạo UAV do MATD3 điều khiển trong 1 episode\n(● đầu, ✕ cuối, nét chấm = vùng phủ 420 m)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.savefig(os.path.join(out, "fig5_trajectory.png"))
    plt.close(fig)
    return True


# ------------------------------------------------------------------ Bảng
def _welch(df, scen, a, b):
    try:
        from scipy.stats import ttest_ind
    except ImportError:
        return np.nan
    x = df[(df.eval_scenario == scen) & (df.method == a)].cost
    y = df[(df.eval_scenario == scen) & (df.method == b)].cost
    if len(x) < 2 or len(y) < 2:
        return np.nan
    return ttest_ind(x, y, equal_var=False).pvalue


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
                p = _welch(df, s, "matd3", m) if m != "matd3" else np.nan
                row += [f"{mu:.3f} ± {sd:.3f}", diff, "" if np.isnan(p) else f"{p:.3f}"]
            lines.append("| " + " | ".join(row) + " |")
        lines += ["", "Chênh lệch = (J_phương_pháp − J_MATD3) / J_phương_pháp. "
                  "p < 0.05 nghĩa là khác biệt có ý nghĩa thống kê (cần ≥ 2 seed).", ""]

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
    from matd3_haps.networks import Actor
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
        from matd3_haps.config import scenario_slug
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    a = p.parse_args()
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
