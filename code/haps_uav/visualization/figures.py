"""Hình 3 (huấn luyện), Hình 4 (chi phí theo tham số) và hình quỹ đạo UAV."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from .data import agg
from .lang import tr
from .style import COLOR, LABEL, MARKER, METHODS, plt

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
            ax.plot(x, mu, color=COLOR[m], lw=2, label=f"{tr(LABEL[m])} ({len(files)} seed)")
            if len(files) > 1:
                ax.fill_between(x, mu - sd, mu + sd, color=COLOR[m], alpha=0.18, lw=0)
    if not any_data:
        plt.close(fig)
        return False
    if not df.empty:      # đường ngang: chi phí của các luật cố định
        for r in ["fixed", "centroid", "haps_heavy"]:
            mu, _, k = agg(df, "nominal", r)
            if k:
                axes[1].axhline(mu, color=COLOR[r], lw=1.5, ls="--", label=f"{tr(LABEL[r])} {tr('(luật)')}")
    axes[0].set(title=tr("(a) Phần thưởng mỗi episode"), xlabel="Episode", ylabel=tr("Tổng phần thưởng"))
    axes[1].set(title=tr("(b) Chi phí hệ thống J (TB mỗi slot)"), xlabel="Episode", ylabel=tr("Chi phí J"))
    axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.suptitle(tr("Quá trình huấn luyện (tải danh định, M = 3, K = 20; TB trượt 20 episode)"), fontsize=10)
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
                    label=tr(LABEL[m]), markeredgecolor="white", markeredgewidth=1)
    ax.set(xlabel=xlabel, ylabel=tr("Chi phí hệ thống J"), title=title)
    return ok


def fig4(df, out):
    if df.empty:
        return False
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    ok = []
    ok.append(_line_panel(axes[0], df, [0.4, 0.8, 1.2], ["hard:D=0.4", "hard:D=0.8", "hard"],
                          tr("Kích thước nhiệm vụ D (Mbit)"), tr("(a) Theo kích thước nhiệm vụ")))
    ok.append(_line_panel(axes[1], df, [600, 800, 1000, 1200, 1400],
                          ["hard:c=600", "hard:c=800", "hard:c=1000", "hard:c=1200", "hard"],
                          tr("Mật độ chu kỳ c (chu kỳ/bit)"), tr("(b) Theo mật độ chu kỳ")))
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
        ax.bar(x, mu, width=w * 0.9, yerr=[v[1] for v in vals], color=COLOR[m], label=tr(LABEL[m]),
               capsize=2, error_kw={"lw": 1})
    ax.set_xticks(range(len(groups)), [g for g, _ in groups])
    ax.set(ylabel=tr("Chi phí hệ thống J"), title=tr("(c) Theo số UAV (tải danh định)"))
    ok.append(okc)
    ok.append(_line_panel(axes[3], df, [10, 20, 30, 40],
                          ["nominal:K=10", "nominal", "nominal:K=30", "nominal:K=40"],
                          tr("Số thiết bị K"), tr("(d) Theo số thiết bị (huấn luyện với K = 20)")))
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
    fig.suptitle(tr("Chi phí hệ thống theo tham số nhiệm vụ, số UAV và số thiết bị "
                    "(thanh lỗi = độ lệch chuẩn qua các seed)"), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_cost.png"))
    plt.close(fig)
    return True


# ------------------------------------------------------------------ Hình 5
def fig5(runs, out):
    from ..environment import HapsUavEnv
    from ..training import is_trained, load_policy, test_seeds
    d = os.path.join(runs, "nominal", "matd3", "seed0")
    if not is_trained(d):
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
    ax.scatter(w0[:, 0], w0[:, 1], s=18, color="#9c9c9c", label=tr("Thiết bị (đầu episode)"), zorder=2)
    ax.scatter(env.w[:, 0], env.w[:, 1], s=18, facecolor="none", edgecolor="#555555",
               label=tr("Thiết bị (cuối episode)"), zorder=2)
    uav_cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    for m in range(env.M):
        c = uav_cols[m % len(uav_cols)]
        ax.plot(path[:, m, 0], path[:, m, 1], color=c, lw=2, label=f"UAV {m + 1}", zorder=3)
        ax.scatter(*path[0, m], marker="o", s=60, color=c, edgecolor="white", zorder=4)
        ax.scatter(*path[-1, m], marker="X", s=90, color=c, edgecolor="white", zorder=4)
        ax.add_patch(plt.Circle(path[-1, m], cfg.coverage, color=c, fill=False, ls=":", lw=1))
    ax.scatter(*env.haps_xy, marker="*", s=220, color="#333333", label=tr("HAPS (hình chiếu)"), zorder=5)
    ax.set(xlim=(0, cfg.L), ylim=(0, cfg.L), xlabel="x (m)", ylabel="y (m)", aspect="equal",
           title=tr("Quỹ đạo UAV do MATD3 điều khiển trong 1 episode\n(● đầu, ✕ cuối, nét chấm = vùng phủ 420 m)"))
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.savefig(os.path.join(out, "fig5_trajectory.png"))
    plt.close(fig)
    return True
