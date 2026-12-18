"""Vẽ các sơ đồ minh họa dùng trong báo cáo (cần graphviz và matplotlib).

    python ve_so_do/ve_so_do.py            # (chạy trong code/) ghi các file PNG vào bao_cao/so_do/
    python ve_so_do/ve_so_do.py --lang en  # chữ tiếng Anh, ghi vào bao_cao/so_do/en/ (cho bài IEEE)
"""
import argparse
import os
import re
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                   "bao_cao", "so_do")
os.makedirs(OUT, exist_ok=True)
FONT = "DejaVu Sans"
LANG = "vi"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ban_dich_en import EN  # noqa: E402


def T(s):
    """Chữ trên hình theo ngôn ngữ đã chọn."""
    return EN.get(s, s) if LANG == "en" else s


def _dich_dot(src):
    """Dịch mọi nhãn label="..." trong mã Graphviz."""
    if LANG != "en":
        return src
    return re.sub(r'label="((?:[^"\\]|\\.)*)"', lambda m: 'label="' + EN.get(m.group(1), m.group(1)) + '"', src)
plt.rcParams.update({"font.family": FONT, "savefig.dpi": 200, "savefig.bbox": "tight"})


def dot(name, src, engine="dot"):
    """Biên dịch mã Graphviz thành PNG."""
    path = os.path.join(OUT, name + ".png")
    try:
        subprocess.run([engine, "-Tpng", "-Gdpi=170", "-o", path], input=_dich_dot(src).encode("utf-8"),
                       check=True)
    except FileNotFoundError:
        raise SystemExit(f"Không tìm thấy lệnh '{engine}' của Graphviz. Cài Graphviz "
                         "(https://graphviz.org/download/) và thêm vào PATH rồi chạy lại.") from None
    return path


COMMON = f'''graph [fontname="{FONT}", bgcolor="white", pad="0.2"];
node [fontname="{FONT}", fontsize=12, style="rounded,filled", shape=box, fillcolor="#f4f6f9", color="#5b6b7f", penwidth=1.2];
edge [fontname="{FONT}", fontsize=10, color="#5b6b7f"];
'''


# ---------------------------------------------------------------- 1. mô hình hệ thống
def system_model():
    fig, ax = plt.subplots(figsize=(9, 5.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6.4); ax.axis("off")
    ax.add_patch(Rectangle((0.3, 0.2), 9.4, 0.5, color="#e8efe3"))
    ax.text(9.6, 0.35, T("Mặt đất – vùng 1000 m × 1000 m"), ha="right", fontsize=9, color="#4b6b3a")
    # HAPS
    ax.add_patch(Rectangle((4.2, 5.4), 1.6, 0.45, color="#1f3864"))
    ax.text(5.0, 5.62, "HAPS", color="white", ha="center", va="center", fontweight="bold")
    ax.text(6.0, 5.62, "20 km · CPU 35 GHz · 8 MHz", fontsize=9, va="center")
    uavs = [(2.0, 3.0), (5.0, 3.1), (8.0, 2.9)]
    cols = ["#257de0", "#f47230", "#00b894"]
    devs = [(1.0, 0.9), (1.7, 1.1), (2.6, 0.95), (3.3, 1.2), (4.3, 1.0), (5.2, 1.15), (5.9, 0.9),
            (7.2, 1.05), (8.1, 0.95), (8.9, 1.2), (9.4, 0.85)]
    assign = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, None]
    for (x, y), c in zip(uavs, cols):
        ax.add_patch(Circle((x, 1.0), 1.45, color=c, alpha=0.08))
        ax.plot([x - 0.35, x + 0.35], [y, y], color=c, lw=4)
        ax.plot([x], [y + 0.12], marker="o", color=c, ms=10)
    ax.text(0.3, 3.75, T("UAV: 100 m · CPU 8 GHz · 3 MHz · bán kính phủ 420 m"), fontsize=9,
            bbox=dict(fc="white", ec="none", alpha=0.9))
    for i, ((x, y), a) in enumerate(zip(devs, assign)):
        ax.add_patch(Rectangle((x - 0.1, y - 0.1), 0.2, 0.2, color="#555555"))
        if a is not None:
            ux, uy = uavs[a]
            ax.add_patch(FancyArrowPatch((x, y + 0.12), (ux, uy - 0.1), arrowstyle="-|>", mutation_scale=8,
                                         color=cols[a], lw=1))
        if i in (3, 6, 10):
            ax.add_patch(FancyArrowPatch((x, y + 0.12), (5.0, 5.35), arrowstyle="-|>", mutation_scale=8,
                                         color="#1f3864", lw=1, ls="--"))
    ax.text(9.4, 1.55, T("ngoài vùng phủ:\nchỉ dùng HAPS"), fontsize=8, ha="center",
            bbox=dict(fc="white", ec="none", alpha=0.9))
    ax.text(0.4, 1.55, T("Thiết bị IoT"), fontsize=9)
    ax.text(0.3, 6.25, T("→ nét liền: gửi phần việc lên UAV gần nhất\n⇢ nét đứt: gửi phần việc lên HAPS\n"
                         "Phần còn lại xử lý tại thiết bị (0,6 GHz).\nBa phần chạy SONG SONG."), fontsize=9, va="top",
            bbox=dict(fc="white", ec="#cccccc"))
    p = os.path.join(OUT, "so_do_mo_hinh_he_thong.png")
    fig.savefig(p); plt.close(fig)
    return p


# ---------------------------------------------------------------- 2. chia nhiệm vụ ba phần
def task_split():
    fig, ax = plt.subplots(figsize=(8.5, 2.8))
    rows = [("Tại thiết bị  x_loc = 1 − ρ", [("tính toán", 1.1, "#9c9c9c")]),
            ("Tại UAV  x_uav = ρ(1 − η)", [("truyền", 0.35, "#84b9f3"), ("tính toán", 0.5, "#257de0")]),
            ("Tại HAPS  x_haps = ρη", [("truyền", 0.6, "#f6b38a"), ("tính toán", 0.25, "#f47230")])]
    for i, (lab, segs) in enumerate(rows):
        y = 2 - i
        x = 0
        for name, w, c in segs:
            ax.barh(y, w, left=x, color=c, edgecolor="white", height=0.6)
            ax.text(x + w / 2, y, T(name), ha="center", va="center", fontsize=9, color="white")
            x += w
        ax.text(-0.05, y, T(lab), ha="right", va="center", fontsize=10)
    ax.axvline(1.1, color="#e24d4d", ls="--")
    ax.text(1.12, 2.45, T("T_k = max của ba phần"), color="#e24d4d", fontsize=9)
    ax.axvline(1.3, color="#333333", ls=":")
    ax.text(1.32, -0.45, T("hạn chót T_max"), fontsize=9)
    ax.set_xlim(-0.02, 1.8); ax.set_ylim(-0.7, 2.7)
    ax.set_yticks([]); ax.set_xlabel(T("thời gian trong slot (minh họa)"))
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    p = os.path.join(OUT, "so_do_chia_nhiem_vu.png")
    fig.savefig(p); plt.close(fig)
    return p


# ---------------------------------------------------------------- 3. sơ đồ tư duy toàn dự án
MINDMAP = COMMON + '''
graph [layout=twopi, ranksep="1.9", overlap=false, splines=true, root=root];
root [label="Mô phỏng MATD3\\nHAPS – nhiều UAV", fillcolor="#1f3864", fontcolor="white", fontsize=15, shape=ellipse];
node [fillcolor="#dce6f2"];
a [label="Bài toán"]; b [label="Mô hình\\nhệ thống"]; c [label="Thuật toán"]; d [label="Mã nguồn"];
e [label="Thí nghiệm"]; f [label="Kết quả"]; g [label="Phân tích\\nmở rộng"];
root -> {a b c d e f g} [penwidth=2];
node [fillcolor="#f4f6f9", fontsize=10];
a -> {a1 [label="Giảm chi phí J\\n(trễ + năng lượng + trễ hạn)"]; a2 [label="3 UAV, 1 HAPS,\\n20 thiết bị"]};
b -> {b1 [label="Kênh truyền (3)–(4)"]; b2 [label="Tính toán (5)–(9)"]; b3 [label="Di chuyển UAV (1)"]; b4 [label="Bản đồ quyết định\\n(21)–(26)"]};
c -> {c1 [label="MATD3 (đề xuất)"]; c2 [label="MADDPG"]; c3 [label="MAPPO"]; c4 [label="3 luật cố định"]};
d -> {d1 [label="haps_uav/environment"]; d2 [label="haps_uav/algorithms"]; d3 [label="training · experiments"]; d4 [label="visualization · analysis"]};
e -> {e1 [label="Danh định / Tải khó"]; e2 [label="Quét D, c, M, K"]; e3 [label="Biến thể kênh"]; e4 [label="Cắt bỏ (ablation)"]};
f -> {f1 [label="MATD3 thấp nhất\\nJ = 0,190"]; f2 [label="Gần MADDPG,\\nvượt MAPPO và luật"]};
g -> {g1 [label="Độ nhạy tham số"]; g2 [label="Phân rã chi phí"]; g3 [label="Phân bố độ trễ"]; g4 [label="Cận dưới lý thuyết"]};
'''

SLOT = COMMON + '''
rankdir=TB; nodesep=0.3; ranksep=0.32;
node [fillcolor="#eef3fa", width=4.6];
s0 [label="Quan sát o_m(t) – 37 số mỗi UAV", fillcolor="#dce6f2"];
s1 [label="Actor μ_m(o_m) → hành động a_m = [δx, δy, u, h, g]", fillcolor="#fde9d9"];
s2 [label="① Đổi hành động sang ū, h̄, g⁺   (21)–(23)"];
s3 [label="② UAV di chuyển, cắt vào vùng, co theo pin, sửa khoảng cách   (1),(15)–(18)"];
s4 [label="③ Gán thiết bị → UAV gần nhất; tính ζ, ρ, η; chia ba phần x   (24),(25),(2)"];
s5 [label="④ Chia CPU f và băng thông b theo nhu cầu   (26)"];
s6 [label="⑤ Tốc độ truyền R tới UAV và HAPS   (3)–(4)"];
s7 [label="⑥ Độ trễ T_k = max(ba phần), năng lượng E_k = tổng   (5)–(9)"];
s8 [label="⑦ Chi phí J(t) (10) và phần thưởng chung r(t) (27)", fillcolor="#e2f0d9"];
s9 [label="⑧–⑨ Lưu tải, thiết bị di chuyển, sinh nhiệm vụ mới → o(t+1)"];
s0 -> s1 -> s2 -> s3 -> s4 -> s5 -> s6 -> s7 -> s8 -> s9;
s9 -> s0 [label=" slot kế tiếp", constraint=false, style=dashed];
'''

DECISION = COMMON + '''
rankdir=LR; nodesep=0.25; ranksep=0.45;
a [label="Hành động UAV m\\n[δx, δy, u, h, g] ∈ [−1,1]⁵", fillcolor="#fde9d9"];
q [label="Vị trí lệnh\\nq + V_max·Δt·[δx, δy]"]; p [label="Chiếu vào tập khả thi\\ncắt biên · co theo pin\\nsửa d_min = 30 m"];
u [label="ū = (u+1)/2\\nh̄ = (h+1)/2"]; z [label="Hệ số quá tải ζ_m\\n(24)"];
r [label="ρ_k = ū\\nη_k = clip((ω0+ω1ζ)h̄, 0, η_max)\\n(25)"]; x [label="x_loc, x_uav, x_haps\\n(2)"];
g [label="g⁺ ∈ [0,5; 2]\\n(23)"]; f [label="f_k ∝ (z_k)^g⁺\\nb_k ∝ ν_k\\n(26)"];
o [label="Biến của bài toán P1\\nthỏa mọi ràng buộc (12)–(18)", fillcolor="#e2f0d9"];
a -> q -> p -> o; a -> u -> r -> x -> f -> o; z -> r; a -> g -> f;
'''

MATD3 = COMMON + '''
rankdir=LR; nodesep=0.35; ranksep=0.5; compound=true;
subgraph cluster_exec { label="Thực thi phi tập trung (trên mỗi UAV)"; style="rounded,dashed"; color="#257de0"; fontname="''' + FONT + '''";
  o1 [label="o_1 (37)"]; o2 [label="o_2 (37)"]; o3 [label="o_3 (37)"];
  A1 [label="Actor μ_1\\n37→128→128→5", fillcolor="#fde9d9"]; A2 [label="Actor μ_2", fillcolor="#fde9d9"]; A3 [label="Actor μ_3", fillcolor="#fde9d9"];
  o1 -> A1; o2 -> A2; o3 -> A3; }
env [label="Môi trường\\nHapsUavEnv", fillcolor="#dce6f2"];
A1 -> env [label="a_1"]; A2 -> env [label="a_2"]; A3 -> env [label="a_3"];
buf [label="Bộ nhớ phát lại\\n(o, a, r, o′, d)", fillcolor="#fff2cc", shape=cylinder];
env -> buf [label="r(t), o(t+1)"];
subgraph cluster_train { label="Huấn luyện tập trung"; style="rounded,dashed"; color="#f47230"; fontname="''' + FONT + '''";
  C1 [label="2 critic Q_m,1, Q_m,2\\n(o, a) → 256→256→1", fillcolor="#e2f0d9"];
  T [label="Mạng đích μ′, Q′\\ncập nhật mềm τ = 0,001"];
  y [label="Mục tiêu y = r + γ·min(Q′_1, Q′_2)\\nhành động đích + nhiễu cắt"]; }
buf -> C1 [label="lô 16 mẫu"]; T -> y -> C1 [label="MSE"];
C1 -> A1 [label="∇Q (mỗi 2 bước)", style=dashed, lhead=cluster_exec];
'''

TD3 = COMMON + '''
rankdir=LR; nodesep=0.3; ranksep=0.5;
p [label="Vấn đề của DDPG/MADDPG:\\nước lượng Q bị đánh giá QUÁ CAO\\nvì max trên ước lượng nhiễu", fillcolor="#f8d7d7"];
m1 [label="① Twin critics\\nlấy min(Q′_1, Q′_2)\\n→ triệt tiêu thiên lệch dương", fillcolor="#e2f0d9"];
m2 [label="② Làm mượt hành động đích\\na′ + clip(N(0, 0,2²), ±0,4)\\n→ Q trơn, khó bị khai thác", fillcolor="#e2f0d9"];
m3 [label="③ Cập nhật trễ\\nactor & mạng đích mỗi n_d = 2 bước\\n→ critic ổn định trước", fillcolor="#e2f0d9"];
r [label="MATD3 = MADDPG + ①②③\\nhọc ổn định hơn ở tác vụ liên tục", fillcolor="#dce6f2"];
p -> {m1 m2 m3} -> r;
'''

PIPELINE = COMMON + '''
rankdir=LR; nodesep=0.3; ranksep=0.45;
c [label="config/\\ntham số + kịch bản", fillcolor="#dce6f2"]; t [label="train.py /\\nrun_experiments.py", fillcolor="#fde9d9"];
r [label="runs/<kịch bản>/<pp>/seed<k>/\\nmetrics.csv · val.csv · best.pt"]; e [label="Đánh giá best.pt\\ntrên seed kiểm tra"];
res [label="results/<nhóm>.csv"]; pl [label="plot_results.py", fillcolor="#fde9d9"]; an [label="run_analysis.py", fillcolor="#fde9d9"];
fg [label="figures/: Hình 3, 4, 5\\ntables.md: Bảng 3–6", fillcolor="#e2f0d9"]; fa [label="figures/analysis/:\\nHình A1–A4", fillcolor="#e2f0d9"];
c -> t -> r -> e -> res -> pl -> fg; res -> an -> fa; r -> an;
r -> t [label=" mỗi 25 episode:\\n kiểm định, giữ checkpoint tốt nhất", style=dashed, constraint=false];
'''

CODE = COMMON + '''
rankdir=LR; nodesep=0.12; ranksep=0.35;
node [fontsize=10];
root [label="haps_uav/", fillcolor="#1f3864", fontcolor="white"];
node [fillcolor="#dce6f2"];
cfg [label="config/"]; env [label="environment/"]; alg [label="algorithms/"]; trn [label="training/"]; exp [label="experiments/"]; vis [label="visualization/"]; ana [label="analysis/"];
root -> {cfg env alg trn exp vis ana};
node [fillcolor="#f4f6f9"];
cfg -> {cf1 [label="params.py: tham số Bảng 2"]; cf2 [label="scenarios.py: \\"hard:D=0.8\\""]};
env -> {en1 [label="env.py: điều phối 1 slot"]; en2 [label="tasks · mobility"]; en3 [label="decision_map"]; en4 [label="channel · computation"]; en5 [label="observation (37 số)"]};
alg -> {al1 [label="matd3.py (→ MADDPG)"]; al2 [label="mappo.py"]; al3 [label="rule_based.py"]; al4 [label="networks · replay_buffer · factory"]};
trn -> {tr1 [label="trainer.py"]; tr2 [label="evaluator.py"]; tr3 [label="seeds.py"]};
exp -> {ex1 [label="registry · planner · jobs"]};
vis -> {vi1 [label="figures · tables · style · data"]};
ana -> {an1 [label="sensitivity · behaviour · plots"]};
'''

EXPMAP = COMMON + '''
rankdir=LR; nodesep=0.15; ranksep=0.6;
node [fillcolor="#fde9d9"];
main [label="--exp main"]; sweep [label="--exp sweep"]; swarm [label="--exp swarm"]; dev [label="--exp devices"];
ch [label="--exp channel"]; abl [label="--exp ablation"]; eta [label="--exp etacap"]; ana [label="run_analysis.py"];
node [fillcolor="#e2f0d9"];
f3 [label="Hình 3: hội tụ"]; tb [label="Bảng so sánh chính"]; f4ab [label="Hình 4(a)(b): quét D, c"]; f4c [label="Hình 4(c): 3 vs 5 UAV"];
f4d [label="Hình 4(d): K = 10…40"]; t3 [label="Bảng 3: kênh"]; t4 [label="Bảng 4: cắt bỏ"]; t5 [label="Bảng 5: η_max"]; t6 [label="Bảng 6: mở rộng"];
a1 [label="Hình A1–A4:\\nphân tích mở rộng"];
main -> {f3 tb}; main -> f4c; sweep -> f4ab; swarm -> {f4c t6}; dev -> f4d; ch -> t3; abl -> t4; eta -> t5; ana -> a1;
'''

RUN = COMMON + '''
rankdir=TB; nodesep=0.3; ranksep=0.3;
node [fillcolor="#f4f6f9", width=5.2, fontname="DejaVu Sans Mono", fontsize=10];
i [label="pip install -r requirements.txt"]; t [label="python tests/test_env.py   → kiểm tra mô hình"];
q [label="python train.py --algo matd3 --episodes 150   → thử nhanh"];
e [label="python run_experiments.py --exp main --preset quick --workers 4"];
p [label="python plot_results.py   → figures/"]; a [label="python run_analysis.py   → figures/analysis/"];
i -> t -> q -> e -> p -> a;
'''


def main():
    global LANG, OUT
    p = argparse.ArgumentParser(description="Vẽ các sơ đồ minh họa")
    p.add_argument("--lang", default="vi", choices=["vi", "en"])
    LANG = p.parse_args().lang
    if LANG == "en":
        OUT = os.path.join(OUT, "en")
        os.makedirs(OUT, exist_ok=True)
    out = [system_model(), task_split(),
           dot("so_do_tu_duy_du_an", "digraph G {" + MINDMAP + "}", engine="twopi"),
           dot("so_do_mot_slot", "digraph G {" + SLOT + "}"),
           dot("so_do_ban_do_quyet_dinh", "digraph G {" + DECISION + "}"),
           dot("so_do_matd3", "digraph G {" + MATD3 + "}"),
           dot("so_do_td3", "digraph G {" + TD3 + "}"),
           dot("so_do_quy_trinh", "digraph G {" + PIPELINE + "}"),
           dot("so_do_ma_nguon", "digraph G {" + CODE + "}"),
           dot("so_do_thi_nghiem", "digraph G {" + EXPMAP + "}"),
           dot("so_do_cach_chay", "digraph G {" + RUN + "}")]
    for p in out:
        print("Đã vẽ", p)


if __name__ == "__main__":
    main()
