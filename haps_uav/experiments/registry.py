"""Danh sách thí nghiệm của bài báo: kịch bản, điểm quét và biến thể cắt bỏ."""
LEARNED = ["matd3", "maddpg", "mappo"]
RULES = ["fixed", "centroid", "haps_heavy"]

NOMINAL, HARD = "nominal", "hard"
SWEEP_D = ["hard:D=0.4", "hard:D=0.8"]                      # + hard (D=1.2)
SWEEP_C = ["hard:c=600", "hard:c=800", "hard:c=1000", "hard:c=1200"]   # + hard (c=1400)
SWARM = "nominal:M=5,K=40,L=1291"
DEVICE_K = [10, 30, 40]
CHANNELS = ["nominal:channel=los", "nominal:channel=interference", "nominal:B_h=3e6"]

# Biến thể MATD3 cho Bảng 4 và 5: tên -> (env_over, agent_over)
ABLATIONS = {
    "matd3_no_twin": ({}, {"twin_critics": False}),
    "matd3_no_smooth": ({}, {"target_smoothing": False}),
    "matd3_no_delay": ({}, {"delayed_updates": False}),
    "matd3_no_overload": ({"omega1": 0.0}, {}),
    "matd3_fixed_exp": ({"fixed_exponent": True}, {}),
    "matd3_equal_split": ({"equal_split": True}, {}),
    "matd3_reward_J": ({"lambda_F": 0.0, "lambda_C": 0.0, "lambda_I": 0.0}, {}),
    "matd3_no_repair_pen": ({"lambda_C": 0.0}, {}),
}
ETACAP = {"matd3_eta0.6": ({"eta_max": 0.6}, {}), "matd3_eta1.0": ({"eta_max": 1.0}, {})}
