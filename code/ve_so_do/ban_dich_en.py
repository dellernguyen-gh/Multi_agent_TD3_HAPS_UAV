r"""Bản dịch tiếng Anh cho chữ trên các sơ đồ (dùng với: python ve_so_do/ve_so_do.py --lang en).

Khóa là đúng chuỗi tiếng Việt trong ve_so_do.py (với sơ đồ Graphviz, "\n" là hai ký tự
gạch chéo + n như trong mã nguồn Graphviz).
"""

EN = {
    # ----- hình matplotlib: mô hình hệ thống, chia nhiệm vụ
    "Mặt đất – vùng 1000 m × 1000 m": "Ground – 1000 m × 1000 m area",
    "UAV: 100 m · CPU 8 GHz · 3 MHz · bán kính phủ 420 m": "UAV: 100 m · CPU 8 GHz · 3 MHz · coverage radius 420 m",
    "ngoài vùng phủ:\nchỉ dùng HAPS": "outside coverage:\nHAPS only",
    "Thiết bị IoT": "IoT devices",
    "→ nét liền: gửi phần việc lên UAV gần nhất\n⇢ nét đứt: gửi phần việc lên HAPS\n"
    "Phần còn lại xử lý tại thiết bị (0,6 GHz).\nBa phần chạy SONG SONG.":
        "→ solid: share offloaded to the nearest UAV\n⇢ dashed: share offloaded to the HAPS\n"
        "The rest is computed on the device (0.6 GHz).\nThe three parts run IN PARALLEL.",
    "Tại thiết bị  x_loc = 1 − ρ": "On device  x_loc = 1 − ρ",
    "Tại UAV  x_uav = ρ(1 − η)": "At UAV  x_uav = ρ(1 − η)",
    "Tại HAPS  x_haps = ρη": "At HAPS  x_haps = ρη",
    "tính toán": "compute",
    "truyền": "upload",
    "T_k = max của ba phần": "T_k = max of the three parts",
    "hạn chót T_max": "deadline T_max",
    "thời gian trong slot (minh họa)": "time within the slot (illustrative)",
    # ----- sơ đồ tư duy
    r"Mô phỏng MATD3\nHAPS – nhiều UAV": r"MATD3 simulation\nHAPS – multi-UAV",
    "Bài toán": "Problem",
    r"Mô hình\nhệ thống": r"System\nmodel",
    "Thuật toán": "Algorithms",
    "Mã nguồn": "Source code",
    "Thí nghiệm": "Experiments",
    "Kết quả": "Results",
    r"Phân tích\nmở rộng": r"Extended\nanalysis",
    r"Giảm chi phí J\n(trễ + năng lượng + trễ hạn)": r"Minimise cost J\n(latency + energy + deadline)",
    r"3 UAV, 1 HAPS,\n20 thiết bị": r"3 UAVs, 1 HAPS,\n20 devices",
    "Kênh truyền (3)–(4)": "Channel (3)–(4)",
    "Tính toán (5)–(9)": "Computing (5)–(9)",
    "Di chuyển UAV (1)": "UAV mobility (1)",
    r"Bản đồ quyết định\n(21)–(26)": r"Decision map\n(21)–(26)",
    "MATD3 (đề xuất)": "MATD3 (proposed)",
    "3 luật cố định": "3 rule-based baselines",
    "Danh định / Tải khó": "Nominal / hard load",
    "Quét D, c, M, K": "Sweeps of D, c, M, K",
    "Biến thể kênh": "Channel variants",
    "Cắt bỏ (ablation)": "Ablation",
    r"MATD3 thấp nhất\nJ = 0,190": r"MATD3 lowest\nJ = 0.190",
    r"Gần MADDPG,\nvượt MAPPO và luật": r"Close to MADDPG,\nbeats MAPPO and rules",
    "Độ nhạy tham số": "Parameter sensitivity",
    "Phân rã chi phí": "Cost decomposition",
    "Phân bố độ trễ": "Latency distribution",
    "Cận dưới lý thuyết": "Theoretical lower bound",
    # ----- một slot
    "Quan sát o_m(t) – 37 số mỗi UAV": "Observation o_m(t) – 37 numbers per UAV",
    "Actor μ_m(o_m) → hành động a_m = [δx, δy, u, h, g]": "Actor μ_m(o_m) → action a_m = [δx, δy, u, h, g]",
    "① Đổi hành động sang ū, h̄, g⁺   (21)–(23)": "① Map action to ū, h̄, g⁺   (21)–(23)",
    "② UAV di chuyển, cắt vào vùng, co theo pin, sửa khoảng cách   (1),(15)–(18)":
        "② UAVs move, clip to area, scale by battery, repair separation   (1),(15)–(18)",
    "③ Gán thiết bị → UAV gần nhất; tính ζ, ρ, η; chia ba phần x   (24),(25),(2)":
        "③ Associate devices → nearest UAV; compute ζ, ρ, η; split x   (24),(25),(2)",
    "④ Chia CPU f và băng thông b theo nhu cầu   (26)": "④ Demand-aware CPU f and bandwidth b allocation   (26)",
    "⑤ Tốc độ truyền R tới UAV và HAPS   (3)–(4)": "⑤ Uplink rates R to UAV and HAPS   (3)–(4)",
    "⑥ Độ trễ T_k = max(ba phần), năng lượng E_k = tổng   (5)–(9)":
        "⑥ Latency T_k = max(three parts), energy E_k = sum   (5)–(9)",
    "⑦ Chi phí J(t) (10) và phần thưởng chung r(t) (27)": "⑦ Cost J(t) (10) and shared reward r(t) (27)",
    "⑧–⑨ Lưu tải, thiết bị di chuyển, sinh nhiệm vụ mới → o(t+1)":
        "⑧–⑨ Store loads, move devices, draw new tasks → o(t+1)",
    " slot kế tiếp": " next slot",
    # ----- bản đồ quyết định
    r"Hành động UAV m\n[δx, δy, u, h, g] ∈ [−1,1]⁵": r"Action of UAV m\n[δx, δy, u, h, g] ∈ [−1,1]⁵",
    r"Vị trí lệnh\nq + V_max·Δt·[δx, δy]": r"Commanded position\nq + V_max·Δt·[δx, δy]",
    r"Chiếu vào tập khả thi\ncắt biên · co theo pin\nsửa d_min = 30 m":
        r"Projection onto feasible set\nclip to area · scale by battery\nrepair d_min = 30 m",
    r"Hệ số quá tải ζ_m\n(24)": r"Overload factor ζ_m\n(24)",
    r"g⁺ ∈ [0,5; 2]\n(23)": r"g⁺ ∈ [0.5, 2]\n(23)",
    r"Biến của bài toán P1\nthỏa mọi ràng buộc (12)–(18)": r"Variables of problem P1\nsatisfying all constraints (12)–(18)",
    # ----- MATD3, TD3
    "Thực thi phi tập trung (trên mỗi UAV)": "Decentralised execution (on each UAV)",
    r"Môi trường\nHapsUavEnv": r"Environment\nHapsUavEnv",
    r"Bộ nhớ phát lại\n(o, a, r, o′, d)": r"Replay buffer\n(o, a, r, o′, d)",
    "Huấn luyện tập trung": "Centralised training",
    r"2 critic Q_m,1, Q_m,2\n(o, a) → 256→256→1": r"2 critics Q_m,1, Q_m,2\n(o, a) → 256→256→1",
    r"Mạng đích μ′, Q′\ncập nhật mềm τ = 0,001": r"Target networks μ′, Q′\nsoft update τ = 0.001",
    r"Mục tiêu y = r + γ·min(Q′_1, Q′_2)\nhành động đích + nhiễu cắt":
        r"Target y = r + γ·min(Q′_1, Q′_2)\ntarget action + clipped noise",
    "lô 16 mẫu": "batch of 16",
    "∇Q (mỗi 2 bước)": "∇Q (every 2 steps)",
    r"Vấn đề của DDPG/MADDPG:\nước lượng Q bị đánh giá QUÁ CAO\nvì max trên ước lượng nhiễu":
        r"Problem of DDPG/MADDPG:\nQ is OVERESTIMATED\nbecause of max over noisy estimates",
    r"① Twin critics\nlấy min(Q′_1, Q′_2)\n→ triệt tiêu thiên lệch dương":
        r"① Twin critics\ntake min(Q′_1, Q′_2)\n→ cancels the positive bias",
    r"② Làm mượt hành động đích\na′ + clip(N(0, 0,2²), ±0,4)\n→ Q trơn, khó bị khai thác":
        r"② Target policy smoothing\na′ + clip(N(0, 0.2²), ±0.4)\n→ smoother Q, harder to exploit",
    r"③ Cập nhật trễ\nactor & mạng đích mỗi n_d = 2 bước\n→ critic ổn định trước":
        r"③ Delayed updates\nactor & targets every n_d = 2 steps\n→ critic settles first",
    r"MATD3 = MADDPG + ①②③\nhọc ổn định hơn ở tác vụ liên tục":
        r"MATD3 = MADDPG + ①②③\nmore stable learning for continuous control",
    # ----- quy trình, mã nguồn, thí nghiệm
    r"config/\ntham số + kịch bản": r"config/\nparameters + scenarios",
    r"runs/<kịch bản>/<pp>/seed<k>/\nmetrics.csv · val.csv · best.pt": r"runs/<scenario>/<method>/seed<k>/\nmetrics.csv · val.csv · best.pt",
    r"Đánh giá best.pt\ntrên seed kiểm tra": r"Evaluate best.pt\non test seeds",
    "results/<nhóm>.csv": "results/<group>.csv",
    r"figures/: Hình 3, 4, 5\ntables.md: Bảng 3–6": r"figures/: Figs. 3, 4, 5\ntables.md: Tables 3–6",
    r"figures/analysis/:\nHình A1–A4": r"figures/analysis/:\nFigs. A1–A4",
    r" mỗi 25 episode:\n kiểm định, giữ checkpoint tốt nhất": r" every 25 episodes:\n validate, keep best checkpoint",
    "params.py: tham số Bảng 2": "params.py: Table 2 parameters",
    "env.py: điều phối 1 slot": "env.py: runs one slot",
    "observation (37 số)": "observation (37 numbers)",
    "Hình 3: hội tụ": "Fig. 3: convergence",
    "Bảng so sánh chính": "Main comparison table",
    "Hình 4(a)(b): quét D, c": "Fig. 4(a)(b): sweeps of D, c",
    "Hình 4(c): 3 vs 5 UAV": "Fig. 4(c): 3 vs 5 UAVs",
    "Hình 4(d): K = 10…40": "Fig. 4(d): K = 10…40",
    "Bảng 3: kênh": "Table 3: channels",
    "Bảng 4: cắt bỏ": "Table 4: ablation",
    "Bảng 5: η_max": "Table 5: η_max",
    "Bảng 6: mở rộng": "Table 6: scalability",
    r"Hình A1–A4:\nphân tích mở rộng": r"Figs. A1–A4:\nextended analysis",
    "python tests/test_env.py   → kiểm tra mô hình": "python tests/test_env.py   → model checks",
    "python train.py --algo matd3 --episodes 150   → thử nhanh": "python train.py --algo matd3 --episodes 150   → quick test",
}
