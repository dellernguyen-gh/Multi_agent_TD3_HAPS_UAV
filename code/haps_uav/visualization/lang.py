"""Ngôn ngữ của chữ trên hình: tiếng Việt (mặc định) hoặc tiếng Anh.

Đặt biến môi trường HAPS_UAV_LANG=en (hoặc dùng --lang en của plot_results.py,
run_analysis.py, ve_so_do.py) để vẽ hình có chữ tiếng Anh cho bài viết IEEE.
Hàm tr(s) trả về bản dịch của s nếu có, ngược lại giữ nguyên s.
"""
import os


def lang():
    return os.environ.get("HAPS_UAV_LANG", "vi").lower()


def set_lang(code):
    os.environ["HAPS_UAV_LANG"] = code


def tr(s):
    if lang() != "en":
        return s
    return EN.get(s, s)


EN = {
    # ----- nhãn phương pháp và biến thể
    "MATD3 (đề xuất)": "MATD3 (proposed)",
    " (đề xuất)": " (proposed)",
    "(luật)": "(rule)",
    # ----- Hình 3, 4, 5
    "(a) Phần thưởng mỗi episode": "(a) Episode reward",
    "Tổng phần thưởng": "Total reward",
    "(b) Chi phí hệ thống J (TB mỗi slot)": "(b) System cost J (per-slot mean)",
    "Chi phí J": "Cost J",
    "Quá trình huấn luyện (tải danh định, M = 3, K = 20; TB trượt 20 episode)":
        "Training (nominal load, M = 3, K = 20; 20-episode moving average)",
    "Chi phí hệ thống J": "System cost J",
    "Kích thước nhiệm vụ D (Mbit)": "Task size D (Mbit)",
    "(a) Theo kích thước nhiệm vụ": "(a) vs. task size",
    "Mật độ chu kỳ c (chu kỳ/bit)": "Cycle density c (cycles/bit)",
    "(b) Theo mật độ chu kỳ": "(b) vs. cycle density",
    "(c) Theo số UAV (tải danh định)": "(c) vs. number of UAVs (nominal load)",
    "Số thiết bị K": "Number of devices K",
    "(d) Theo số thiết bị (huấn luyện với K = 20)": "(d) vs. number of devices (trained with K = 20)",
    "Chi phí hệ thống theo tham số nhiệm vụ, số UAV và số thiết bị (thanh lỗi = độ lệch chuẩn qua các seed)":
        "System cost vs. task parameters, number of UAVs and number of devices (error bars = std over seeds)",
    "Thiết bị (đầu episode)": "Devices (episode start)",
    "Thiết bị (cuối episode)": "Devices (episode end)",
    "HAPS (hình chiếu)": "HAPS (ground projection)",
    "Quỹ đạo UAV do MATD3 điều khiển trong 1 episode\n(● đầu, ✕ cuối, nét chấm = vùng phủ 420 m)":
        "UAV trajectories under MATD3 in one episode\n(● start, ✕ end, dotted = 420 m coverage)",
    # ----- Hình A1–A4
    "CPU mỗi UAV F_m (GHz)": "UAV CPU F_m (GHz)",
    "Băng thông HAPS B_h (MHz)": "HAPS bandwidth B_h (MHz)",
    "CPU thiết bị f_loc (GHz)": "Device CPU f_loc (GHz)",
    "Độ cao HAPS H_h (km)": "HAPS altitude H_h (km)",
    "Vận tốc tối đa thiết bị (m/s)": "Max. device speed (m/s)",
    "Độ trễ α·T/T0": "Latency α·T/T0",
    "Năng lượng β·E/E0": "Energy β·E/E0",
    "Phạt trễ hạn γ·v": "Deadline penalty γ·v",
    "(a) Tải danh định": "(a) Nominal load",
    "(b) Tải khó": "(b) Hard load",
    "(b) Tải khó (T_max = 0,6 s)": "(b) Hard load (T_max = 0.6 s)",
    "hạn chót": "deadline",
    "Độ trễ của nhiệm vụ (s)": "Task latency (s)",
    "Tỉ lệ nhiệm vụ (CDF)": "Fraction of tasks (CDF)",
    "Tỉ lệ offload ρ": "Offloading ratio ρ",
    "Tỉ lệ gửi HAPS η": "HAPS share η",
    "Số mũ ưu tiên g⁺": "Priority exponent g⁺",
    "Danh định": "Nominal",
    "Tải khó": "Hard",
}
