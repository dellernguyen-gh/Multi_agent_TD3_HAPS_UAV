"""Kiểu dáng chung cho hình: tên, màu, marker của từng phương pháp.

Bảng màu phân loại cố định (đã kiểm tra an toàn với người mù màu) và mỗi phương pháp
có marker riêng, để hình vẫn đọc được khi in đen trắng.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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
