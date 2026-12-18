"""Vẽ hình minh họa cho các mệnh đề toán học (Chương 4 của báo cáo) và vài sơ đồ tổng hợp.

    python ve_so_do/ve_hinh_chung_minh.py      # (chạy trong code/) ghi các file PNG vào bao_cao/so_do/

Mọi con số được tính trực tiếp từ tham số Bảng 2 của bài báo; số liệu MATD3 và các luật
lấy từ kết quả đầy đủ trong code/results/ (1000 episode).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ve_so_do import COMMON, OUT, dot  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 200, "savefig.bbox": "tight",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6"})
BLUE, ORANGE, GREEN, GREY, RED = "#257de0", "#f47230", "#1a9e5c", "#7a7a7a", "#d64545"

# Tham số Bảng 2
P_TX, BETA0, N0 = 0.2, 1e-3, 4e-21


def rate(b, d, alpha):
    """Tốc độ Shannon (4): b·log2(1 + p·β0·d^-α / (N0·b))."""
    g = P_TX * BETA0 * d ** (-alpha) / N0
    return b * np.log2(1 + g / b)


def save(fig, name):
    path = os.path.join(OUT, name + ".png")
    fig.savefig(path)
    plt.close(fig)
    return path


# ------------------------------------------------ Mệnh đề Shannon: tăng, lõm, bão hòa
def shannon():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    b = np.linspace(1e4, 8e6, 400)
    d_uav = np.hypot(200, 100)
    ax = axes[0]
    ax.plot(b / 1e6, rate(b, d_uav, 2.2) / 1e6, color=BLUE, lw=2, label="Thiết bị → UAV (cách 200 m)")
    ax.plot(b / 1e6, rate(b, 2e4, 2.0) / 1e6, color=ORANGE, lw=2, label="Thiết bị → HAPS (20 km)")
    ax.scatter([3 / 7], [rate(3e6 / 7, d_uav, 2.2) / 1e6], color=BLUE, zorder=3)
    ax.annotate("UAV chia 3 MHz cho 7 thiết bị\n≈ 8,4 Mb/s", (3 / 7, rate(3e6 / 7, d_uav, 2.2) / 1e6),
                (1.6, 20), arrowprops=dict(arrowstyle="->", color=BLUE), fontsize=9)
    ax.scatter([0.4], [rate(4e5, 2e4, 2.0) / 1e6], color=ORANGE, zorder=3)
    ax.annotate("HAPS chia 8 MHz cho 20 thiết bị\n≈ 3,3 Mb/s", (0.4, rate(4e5, 2e4, 2.0) / 1e6),
                (2.6, 6), arrowprops=dict(arrowstyle="->", color=ORANGE), fontsize=9)
    ax.set_xlabel("Băng thông cấp cho thiết bị b (MHz)")
    ax.set_ylabel("Tốc độ R (Mb/s)")
    ax.set_title("(a) R(b) tăng và lõm theo băng thông")
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    bb = np.logspace(4, 10, 400)
    g = P_TX * BETA0 * 2e4 ** -2.0 / N0
    ax.semilogx(bb, rate(bb, 2e4, 2.0) / 1e6, color=ORANGE, lw=2, label="R(b) của HAPS")
    ax.axhline(g / np.log(2) / 1e6, color=GREY, ls="--", label="Giới hạn Γ/ln2 ≈ 180 Mb/s")
    ax.axvline(8e6, color=RED, ls=":", label="Toàn bộ băng HAPS 8 MHz")
    ax.set_xlabel("Băng thông b (Hz, thang log)")
    ax.set_ylabel("Tốc độ R (Mb/s)")
    ax.set_title("(b) R(b) bão hòa khi b → ∞")
    ax.legend(fontsize=8, loc="upper left")
    return save(fig, "hinh_toc_do_shannon")


# ------------------------------------------------ Mệnh đề chia tối ưu (cân bằng độ trễ)
def optimal_split():
    # Thời gian nếu xử lý TOÀN BỘ nhiệm vụ trung bình (D = 0,725 Mb, c = 1000) tại mỗi nơi, gồm cả
    # thời gian truyền: UAV chia 3 MHz, 8 GHz cho 8 thiết bị (cách 200 m), HAPS chia 8 MHz, 35 GHz cho 20.
    D, c = 0.725e6, 1000
    a = np.array([D * c / 0.6e9,
                  D / rate(3e6 / 8, np.hypot(200, 100), 2.2) + D * c / (8e9 / 8),
                  D / rate(8e6 / 20, 20e3, 2.0) + D * c / (35e9 / 20)])     # ≈ (1,21; 0,82; 0,63) s
    inv = 1 / a
    x_star = inv / inv.sum()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    rho = np.linspace(0.01, 0.99, 300)
    best = []
    for r in rho:                                 # với mỗi ρ, chọn η tốt nhất rồi lấy max ba phần
        eta = np.linspace(0, 1, 401)
        T = np.maximum.reduce([(1 - r) * a[0] + 0 * eta, r * (1 - eta) * a[1], r * eta * a[2]])
        best.append(T.min())
    ax.plot(rho, best, color=BLUE, lw=2)
    ax.axvline(x_star[1] + x_star[2], color=GREEN, ls="--", label=f"ρ* = {x_star[1] + x_star[2]:.2f} (tính tay)")
    ax.axvline(0.840, color=ORANGE, ls=":", lw=2, label="ρ = 0,84 (MATD3 học được)")
    ax.set_xlabel("Tỉ lệ offload ρ")
    ax.set_ylabel("Độ trễ tốt nhất max(ba phần) (s)")
    ax.set_title("(a) Độ trễ theo ρ (đã chọn η tốt nhất)")
    ax.legend(fontsize=8)
    ax = axes[1]
    labels = ["Tại chỗ", "UAV", "HAPS"]
    eq = np.array([1 / 3, 1 / 3, 1 / 3])
    w = 0.35
    xs = np.arange(3)
    ax.bar(xs - w / 2, eq * a, w, color=GREY, label="Chia đều 1/3")
    ax.bar(xs + w / 2, x_star * a, w, color=GREEN, label="Chia tối ưu x*")
    ax.axhline(x_star[0] * a[0], color=GREEN, ls="--", lw=1)
    ax.set_xticks(xs, labels)
    ax.set_ylabel("Thời gian của từng phần (s)")
    ax.set_title(f"(b) Chia tối ưu làm ba phần xong cùng lúc (T* = {1 / inv.sum():.2f} s)")
    ax.legend(fontsize=8)
    return save(fig, "hinh_chia_toi_uu")


# ------------------------------------------------ Mệnh đề số mũ ưu tiên g
def exponent():
    g = np.linspace(0.5, 2.0, 200)
    z = np.array([1.0, 2.0, 4.0])
    share = z[None, :] ** g[:, None] / (z[None, :] ** g[:, None]).sum(1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    for i, (c, lab) in enumerate(zip([GREEN, BLUE, RED], ["nhu cầu 1 (ít gấp)", "nhu cầu 2", "nhu cầu 4 (gấp nhất)"])):
        ax.plot(g, share[:, i] * 8, color=c, lw=2, label=lab)
    ax.axvline(1, color=GREY, ls=":")
    ax.text(1.02, 5.6, "g = 1: tỉ lệ đúng\ntheo nhu cầu", fontsize=8)
    ax.set_xlabel("Số mũ ưu tiên g⁺")
    ax.set_ylabel("CPU được cấp (GHz, UAV 8 GHz)")
    ax.set_title("(a) Nhu cầu khác nhau: g lớn dồn CPU cho việc gấp")
    ax.legend(fontsize=8)
    ax = axes[1]
    for c in (GREEN, BLUE, RED):
        ax.plot(g, np.full_like(g, 8 / 3), color=c, lw=2, alpha=0.8)
    ax.set_ylim(0, 6)
    ax.set_xlabel("Số mũ ưu tiên g⁺")
    ax.set_ylabel("CPU được cấp (GHz)")
    ax.set_title("(b) Nhu cầu bằng nhau (tải khó): g vô tác dụng")
    ax.text(0.55, 3.0, "ba thiết bị đều nhận 8/3 GHz với mọi g", fontsize=9)
    return save(fig, "hinh_so_mu_g")


# ------------------------------------------------ Mệnh đề ước lượng quá cao / clipped double-Q
def overestimation():
    rng = np.random.default_rng(0)
    e = rng.normal(0, 1, (200000, 2))
    mx, mn = e.max(1), e.min(1)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bins = np.linspace(-4, 4, 81)
    ax.hist(mx, bins, density=True, alpha=0.55, color=RED, label="max(Q̂₁, Q̂₂): actor chọn chỗ sai số dương")
    ax.hist(mn, bins, density=True, alpha=0.55, color=BLUE, label="min(Q̂₁, Q̂₂): mục tiêu của TD3")
    ax.axvline(0, color="black", lw=1.5, label="Giá trị thật Q")
    ax.axvline(mx.mean(), color=RED, ls="--")
    ax.axvline(mn.mean(), color=BLUE, ls="--")
    ax.text(mx.mean() + 0.1, 0.30, f"+σ/√π ≈ {mx.mean():+.2f}", color=RED, fontsize=9)
    ax.text(mn.mean() - 1.45, 0.30, f"−σ/√π ≈ {mn.mean():+.2f}", color=BLUE, fontsize=9)
    ax.set_xlabel("Sai số ước lượng (đơn vị σ)")
    ax.set_ylabel("Mật độ")
    ax.set_title("Lấy max gây lệch dương; lấy min đổi thành lệch âm", pad=12)
    ax.set_ylim(0, 0.75)
    ax.legend(fontsize=8, loc="upper left")
    return save(fig, "hinh_uoc_luong_qua_cao")


# ------------------------------------------------ Mệnh đề cận dưới ở tải khó
def lower_bound():
    names = ["Cận dưới\n(lý thuyết)", "MATD3", "MADDPG", "MAPPO", "HAPS-heavy", "Centroid", "Fixed"]
    vals = [0.473, 0.863, 0.887, 1.002, 0.986, 1.057, 1.030]   # độ trễ trung bình ở tải khó (s), results/main.csv
    cols = [GREEN, BLUE, ORANGE, "#13b5a8", "#2d8f2d", "#ef7fae", "#f2a900"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(names, vals, color=cols)
    ax.axhline(0.6, color=RED, ls="--", label="Hạn chót T_max = 0,6 s")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylabel("Độ trễ trung bình (s)")
    ax.set_title("Tải khó: chỉ riêng tính toán đã cần ≥ 0,473 s (33,6·10⁹ chu kỳ / 71 GHz)")
    ax.legend(fontsize=9)
    return save(fig, "hinh_can_duoi")


# ------------------------------------------------ Sơ đồ: liên hệ giữa các mệnh đề
def proof_map():
    return dot("so_do_chung_minh", "digraph G { rankdir=LR; " + COMMON + '''
  a [label="Phân bổ (26)\\nđúng dung lượng", fillcolor="#e2efda"];
  b [label="Bản đồ quyết định\\nluôn khả thi", fillcolor="#e2efda"];
  c [label="P2 là cận trên\\ncủa P1", fillcolor="#dce6f2"];
  d [label="R(b) tăng, lõm,\\nbão hòa"];
  e [label="Kết quả mới\nChia tối ưu\\ncân bằng độ trễ", fillcolor="#fde9d9"];
  f [label="Kết quả mới\nSố mũ g vô tác dụng\\nkhi nhu cầu bằng nhau", fillcolor="#fde9d9"];
  g [label="Cận phạt bay 0,017\\nvà pin 56,6 kJ"];
  h [label="Max lệch +σ/√π,\\nmin lệch −σ/√π"];
  i [label="Kích thước 37, 129,\\n22.021 tham số"];
  j [label="Kết quả mới\nCận dưới tải khó\\n0,473 s", fillcolor="#fde9d9"];
  r1 [label="Giải thích: cố định g\\ngiống hệt ở tải khó", shape=note, fillcolor="#fff2cc"];
  r2 [label="Giải thích: ρ, η\\nMATD3 học được", shape=note, fillcolor="#fff2cc"];
  r3 [label="Giải thích: chi phí\\ntải khó > 1,6", shape=note, fillcolor="#fff2cc"];
  r4 [label="Giải thích: bỏ twin\\ncritics tệ hơn", shape=note, fillcolor="#fff2cc"];
  a -> b -> c; a -> j; d -> e; e -> r2; f -> r1; j -> r3; h -> r4; b -> g;
}''')


# ------------------------------------------------ Sơ đồ: các sản phẩm của dự án
def deliverables():
    return dot("so_do_san_pham", "digraph G { rankdir=LR; " + COMMON + '''
  root [label="Yêu cầu\\nbài tập", shape=ellipse, fillcolor="#1f3864", fontcolor="white"];
  y1 [label="1. Báo cáo đầy đủ\\nlý thuyết · mô hình · chứng minh\\nmô phỏng lại · phân tích thêm", fillcolor="#dce6f2"];
  y2 [label="2. Tóm tắt LaTeX\\nchuẩn IEEE 10–12 trang", fillcolor="#dce6f2"];
  y3 [label="3. Code mô phỏng\\ncó chú thích", fillcolor="#dce6f2"];
  f1 [label="bao_cao/bao_cao.tex\\nbao_cao/bao_cao.pdf (51 trang)"];
  f2 [label="ieee/ieee_paper.tex\\nieee/ieee_paper.pdf (IEEEtran)"];
  f3 [label="haps_uav/ · train.py · run_experiments.py\\nplot_results.py · run_analysis.py"];
  f4 [label="code/ket_qua_mau/ (hình, CSV)\\nbao_cao/so_do/ (sơ đồ)"];
  root -> y1 -> f1; root -> y2 -> f2; root -> y3 -> f3; y1 -> f4; y3 -> f4;
}''')


# ------------------------------------------------ Sơ đồ: off-policy và on-policy
def on_off_policy():
    return dot("so_do_on_off_policy", "digraph G { rankdir=LR; " + COMMON + '''
  subgraph cluster_off { label="Off-policy: MATD3, MADDPG"; style="rounded,dashed"; color="#257de0"; fontname="DejaVu Sans";
    o1 [label="Tương tác 1 bước"]; o2 [label="Bộ nhớ phát lại\\n(giữ tới 3·10⁵ bước)", shape=cylinder, fillcolor="#fff2cc"];
    o3 [label="Lấy ngẫu nhiên lô 16\\ncập nhật mỗi bước"]; o1 -> o2 -> o3; o3 -> o1 [label="dùng lại dữ liệu cũ\\nnhiều lần", style=dashed]; }
  subgraph cluster_on { label="On-policy: MAPPO"; style="rounded,dashed"; color="#f47230"; fontname="DejaVu Sans";
    p1 [label="Thu thập 5 episode\\nbằng chính sách hiện tại"]; p2 [label="10 epoch cập nhật\\n(mục tiêu cắt, GAE)"];
    p3 [label="Bỏ toàn bộ dữ liệu", fillcolor="#fde9d9"]; p1 -> p2 -> p3 -> p1; }
}''')


def main():
    for f in (shannon, optimal_split, exponent, overestimation, lower_bound, proof_map, deliverables,
              on_off_policy):
        print("đã vẽ", f())


if __name__ == "__main__":
    main()
