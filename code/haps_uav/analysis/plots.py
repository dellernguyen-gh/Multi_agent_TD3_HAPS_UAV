"""Hình cho các phân tích mở rộng (Hình A1–A4)."""
from __future__ import annotations

import os

import numpy as np

from ..visualization.lang import tr
from ..visualization.style import COLOR, LABEL, MARKER, plt
from .sensitivity import SWEEPS


def plot_sensitivity(df, out_dir):
    """Hình A1: chi phí J theo từng tham số, mỗi ô một tham số."""
    names = [n for n in SWEEPS if n in set(df.sweep)]
    if not names:
        return None
    fig, axes = plt.subplots(1, len(names), figsize=(4.0 * len(names), 3.6))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        _, values, scale, xlabel = SWEEPS[name]
        sub = df[df.sweep == name]
        for m in ["matd3", "maddpg", "fixed", "centroid", "haps_heavy"]:
            s = sub[sub.method == m].groupby("value").cost
            if s.ngroups == 0:
                continue
            mu, sd = s.mean(), s.std().fillna(0)
            ax.errorbar(np.array(mu.index) * scale, mu.values, yerr=sd.values, color=COLOR[m],
                        marker=MARKER[m], ms=6, lw=2, capsize=3, label=tr(LABEL[m]),
                        markeredgecolor="white", markeredgewidth=1)
        ax.set(xlabel=tr(xlabel), ylabel=tr("Chi phí hệ thống J"))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    path = os.path.join(out_dir, "figA1_sensitivity.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_decomposition(dec, out_dir):
    """Hình A2: cột chồng – J tách thành độ trễ, năng lượng, phạt trễ hạn."""
    order = ["matd3", "maddpg", "mappo", "fixed", "centroid", "haps_heavy"]
    parts = [("J_latency", tr("Độ trễ α·T/T0"), "#257de0"), ("J_energy", tr("Năng lượng β·E/E0"), "#f2a600"),
             ("J_deadline", tr("Phạt trễ hạn γ·v"), "#e24d4d")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, scen, title in zip(axes, ["nominal", "hard"], [tr("(a) Tải danh định"), tr("(b) Tải khó")]):
        sub = dec[dec.eval_scenario == scen].groupby("method")[[p for p, _, _ in parts]].mean()
        ms = [m for m in order if m in sub.index]
        bottom = np.zeros(len(ms))
        for key, lab, col in parts:
            v = sub.loc[ms, key].values
            ax.bar(range(len(ms)), v, bottom=bottom, color=col, label=lab, width=0.7,
                   edgecolor="white", linewidth=1)
            bottom += v
        for i, b in enumerate(bottom):
            ax.text(i, b, f"{b:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(ms)), [tr(LABEL[m]).replace(tr(" (đề xuất)"), "") for m in ms], rotation=20)
        ax.set(title=title, ylabel=tr("Chi phí hệ thống J"))
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    path = os.path.join(out_dir, "figA2_cost_decomposition.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_latency_cdf(beh, out_dir):
    """Hình A3: hàm phân phối tích lũy (CDF) độ trễ từng nhiệm vụ, kèm hạn chót."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, scen, title in zip(axes, ["nominal", "hard"], [tr("(a) Tải danh định"), tr("(b) Tải khó (T_max = 0,6 s)")]):
        for m in ["matd3", "fixed", "centroid", "haps_heavy"]:
            if (scen, m) not in beh:
                continue
            x = np.sort(beh[(scen, m)]["latency"])
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=COLOR[m], lw=2, label=tr(LABEL[m]))
        if scen == "hard":
            ax.axvline(0.6, color="#555555", ls="--", lw=1)
            ax.text(0.62, 0.05, tr("hạn chót"), fontsize=8, color="#555555")
        ax.set(title=title, xlabel=tr("Độ trễ của nhiệm vụ (s)"), ylabel=tr("Tỉ lệ nhiệm vụ (CDF)"))
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    path = os.path.join(out_dir, "figA3_latency_cdf.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_behaviour(beh, out_dir):
    """Hình A4: quyết định trung bình của MATD3 theo thời gian (ρ, η, g⁺) ở hai mức tải."""
    keys = [("rho", tr("Tỉ lệ offload ρ")), ("eta", tr("Tỉ lệ gửi HAPS η")), ("g_plus", tr("Số mũ ưu tiên g⁺"))]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, (k, lab) in zip(axes, keys):
        for scen, col, ls in [("nominal", "#257de0", "-"), ("hard", "#e24d4d", "-")]:
            if (scen, "matd3") not in beh:
                continue
            s = beh[(scen, "matd3")]["slots"].groupby("t")[k].mean()
            ax.plot(s.index, s.values, color=col, ls=ls, lw=1.6,
                    label=tr("Danh định") if scen == "nominal" else tr("Tải khó"))
        ax.set(xlabel="Slot", ylabel=lab, title=lab)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, "figA4_policy_behaviour.png")
    fig.savefig(path)
    plt.close(fig)
    return path
