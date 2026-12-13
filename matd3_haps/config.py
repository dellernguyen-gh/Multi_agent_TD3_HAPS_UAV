"""Cấu hình mô phỏng và huấn luyện.

Mọi giá trị mặc định lấy từ Bảng 2 của bài báo:
  T.-H. Nguyen et al., "Multi-agent TD3 for HAPS-assisted Multi-UAV aerial
  edge computing", ICT Express 12 (2026) 1521-1526.

Những tham số bài báo KHÔNG nêu được đánh dấu "[GIẢ ĐỊNH]" và được liệt kê
lại trong file PARAMETERS.md.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class EnvConfig:
    # ----- Kịch bản -----
    M: int = 3                      # số UAV
    K: int = 20                     # số thiết bị mặt đất (IoT)
    L: float = 1000.0               # cạnh vùng phục vụ (m), vùng L x L
    T: int = 200                    # số time slot mỗi episode
    dt: float = 1.0                 # độ dài slot (s)

    # ----- Độ cao -----
    H_u: float = 100.0              # độ cao UAV (m)
    H_h: float = 20_000.0           # độ cao HAPS (m)

    # ----- Năng lực tính toán / băng thông -----
    f_loc: float = 0.6e9            # CPU cục bộ của thiết bị (Hz)
    F_m: float = 8e9                # CPU mỗi UAV (Hz)
    F_h: float = 35e9               # CPU HAPS (Hz)
    B_m: float = 3e6                # băng thông mỗi UAV (Hz)
    B_h: float = 8e6                # băng thông HAPS (Hz)

    # ----- Nhiệm vụ -----
    # load = "nominal": D, c, Tmax rút ngẫu nhiên đều trong khoảng mỗi slot
    # load = "hard": cố định ở đầu khó: D=1.2 Mb, c=1400, Tmax=0.6 s
    load: str = "nominal"
    D_range: Tuple[float, float] = (0.25e6, 1.2e6)      # bit
    c_range: Tuple[float, float] = (600.0, 1400.0)      # chu kỳ/bit
    Tmax_range: Tuple[float, float] = (0.6, 2.0)        # s
    # Ghi đè từng tham số nhiệm vụ (dùng cho quét Hình 4a, 4b). None = theo load.
    D_fixed: float | None = None
    c_fixed: float | None = None
    Tmax_fixed: float | None = None

    # ----- Kênh truyền -----
    p_k: float = 0.2                # công suất phát thiết bị (W)
    beta0: float = 1e-3             # độ lợi tham chiếu tại 1 m
    N0: float = 4e-21               # mật độ phổ công suất nhiễu (W/Hz)
    alpha_m: float = 2.2            # số mũ suy hao đường truyền tới UAV
    alpha_h: float = 2.0            # số mũ suy hao đường truyền tới HAPS
    kappa: float = 1e-28            # hệ số điện dung chuyển mạch hiệu dụng
    # channel = "nominal" | "los" (LoS/NLoS xác suất) | "interference"
    channel: str = "nominal"
    los_a: float = 9.61
    los_b: float = 0.16
    nlos_chi_db: float = 20.0       # suy hao NLoS phụ (dB)
    interf_psi_db: float = -30.0    # hệ số suy giảm nhiễu giao thoa (dB)

    # ----- UAV -----
    V_max: float = 25.0             # vận tốc bay tối đa (m/s)
    d_min: float = 30.0             # khoảng cách an toàn giữa 2 UAV (m)
    E0_uav: float = 250e3           # năng lượng pin ban đầu (J)
    rho_fly: float = 8.0            # năng lượng bay mỗi mét (J/m)
    coverage: float = 420.0         # bán kính phủ sóng ngang của UAV (m)

    # ----- Thiết bị -----
    user_speed_max: float = 1.5     # vận tốc tối đa của thiết bị (m/s)

    # ----- Bản đồ quyết định (decision map) -----
    N_o: int = 8                    # số thiết bị gần nhất trong quan sát
    g_min: float = 0.5
    g_max: float = 2.0
    omega0: float = 0.25
    omega1: float = 0.45
    eta_max: float = 0.85
    rho_out: float = 0.85           # tỉ lệ offload của thiết bị ngoài vùng phủ UAV
    g_h: float = 1.0                # số mũ ưu tiên CPU cố định của HAPS
    u_idle: float = 0.35
    eps_z: float = 1.0              # chu kỳ/s, tránh chia cho 0
    eps_nu: float = 1.0             # bit, tránh chia cho 0
    # Các công tắc cho nghiên cứu cắt bỏ (Bảng 4)
    fixed_exponent: bool = False    # True: g_m^+ ≡ 1
    equal_split: bool = False       # True: chia đều CPU/băng thông thay vì theo nhu cầu

    # ----- Hàm chi phí và phần thưởng -----
    w_alpha: float = 1.0            # trọng số độ trễ
    w_beta: float = 0.08            # trọng số năng lượng
    w_gamma: float = 2.0            # trọng số vi phạm deadline
    T0: float = 2.0                 # chuẩn hoá độ trễ (s)
    E0: float = 1.0                 # chuẩn hoá năng lượng (J)
    lambda_F: float = 2e-5          # phạt năng lượng bay
    lambda_C: float = 0.05          # phạt mỗi lần chiếu/sửa vị trí
    lambda_I: float = 0.005         # phạt UAV "rảnh" mà vẫn offload

    # [GIẢ ĐỊNH] Bố trí UAV ban đầu: đều trên đường tròn bán kính init_radius*L
    init_radius: float = 0.25

    def task_values(self):
        """Trả về (D, c, Tmax) cố định nếu có, ngược lại None (rút ngẫu nhiên)."""
        if self.load == "hard":
            D, c, Tm = self.D_range[1], self.c_range[1], self.Tmax_range[0]
        else:
            D = c = Tm = None
        if self.D_fixed is not None:
            D = self.D_fixed
        if self.c_fixed is not None:
            c = self.c_fixed
        if self.Tmax_fixed is not None:
            Tm = self.Tmax_fixed
        return D, c, Tm


@dataclass
class AgentConfig:
    algo: str = "matd3"             # matd3 | maddpg | mappo
    lr: float = 1e-4                # tốc độ học (MATD3 1e-4, MADDPG 5e-5, MAPPO 2e-5)
    gamma: float = 0.99             # hệ số chiết khấu γ_d
    tau: float = 0.001              # hệ số cập nhật mềm mạng đích
    batch_size: int = 16
    buffer_size: int = 300_000
    actor_hidden: Tuple[int, int] = (128, 128)
    critic_hidden: Tuple[int, int] = (256, 256)
    expl_noise_start: float = 0.3
    expl_noise_end: float = 0.03
    policy_noise: float = 0.2       # σ làm mượt hành động đích
    noise_clip: float = 0.4         # c
    policy_delay: int = 2           # n_d
    # Ba cơ chế TD3 (tắt hết = MADDPG)
    twin_critics: bool = True
    target_smoothing: bool = True
    delayed_updates: bool = True
    # [GIẢ ĐỊNH] số bước khởi động với hành động ngẫu nhiên trước khi học
    warmup_steps: int = 1000
    # [GIẢ ĐỊNH] số bước gradient mỗi bước môi trường
    updates_per_step: int = 1
    # ----- MAPPO -----
    ppo_clip: float = 0.2
    gae_lambda: float = 0.95
    ppo_epochs: int = 10
    rollout_episodes: int = 5
    ppo_minibatches: int = 4        # [GIẢ ĐỊNH]
    ppo_init_log_std: float = -0.7  # [GIẢ ĐỊNH] độ lệch chuẩn ban đầu ≈ 0.5
    ppo_entropy_coef: float = 0.0   # [GIẢ ĐỊNH]
    ppo_value_coef: float = 0.5     # [GIẢ ĐỊNH]
    ppo_max_grad_norm: float = 0.5  # [GIẢ ĐỊNH]


# Tốc độ học được bài báo chọn sau khi quét {3e-4, 1e-4, 5e-5, 2e-5}
PAPER_LR = {"matd3": 1e-4, "maddpg": 5e-5, "mappo": 2e-5}


def algo_defaults(algo: str) -> Dict:
    """Tham số khác nhau giữa các thuật toán học."""
    d = {"algo": algo, "lr": PAPER_LR.get(algo, 1e-4)}
    if algo == "maddpg":
        # MADDPG: một critic, không làm mượt đích, không trì hoãn cập nhật actor
        d.update(twin_critics=False, target_smoothing=False, delayed_updates=False)
    return d


# ---------------------------------------------------------------------------
# Kịch bản (scenario): chuỗi dạng "tên[:khóa=giá_trị,...]"
#   nominal                    – tải danh định, M=3, K=20, 1000 m
#   hard                       – tải khó
#   hard:D=0.8                 – tải khó nhưng kích thước nhiệm vụ 0.8 Mb (Hình 4a)
#   hard:c=1000                – tải khó nhưng mật độ chu kỳ 1000 (Hình 4b)
#   nominal:M=5,K=40,L=1291    – 5 UAV, 40 thiết bị (Hình 4c)
#   nominal:channel=los        – biến thể kênh (Bảng 3)
#   nominal:B_h=3e6            – HAPS bị giới hạn 3 MHz (Bảng 3)
# Có thể ghi đè bất kỳ trường nào của EnvConfig.
# ---------------------------------------------------------------------------
_SHORT = {"D": ("D_fixed", 1e6), "c": ("c_fixed", 1.0), "Tmax": ("Tmax_fixed", 1.0)}


def _cast(field_type, raw: str):
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    try:
        v = float(raw)
        return int(v) if v.is_integer() and ("int" in str(field_type)) else v
    except ValueError:
        return raw


def parse_overrides(text: str) -> Dict:
    out = {}
    if not text:
        return out
    types = {f.name: f.type for f in dataclasses.fields(EnvConfig)}
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=", 1)
        k = k.strip()
        if k in _SHORT:                         # D tính theo Mb
            name, scale = _SHORT[k]
            out[name] = float(v) * scale
        elif k in types:
            out[k] = _cast(types[k], v.strip())
        else:
            raise KeyError(f"Không có tham số môi trường '{k}'")
    return out


def make_env_config(scenario: str = "nominal", **extra) -> EnvConfig:
    base, _, over = scenario.partition(":")
    if base not in ("nominal", "hard"):
        raise ValueError(f"Kịch bản gốc phải là 'nominal' hoặc 'hard', nhận '{base}'")
    kw = {"load": base}
    kw.update(parse_overrides(over))
    kw.update(extra)
    return EnvConfig(**kw)


def scenario_slug(scenario: str) -> str:
    """Tên an toàn cho thư mục."""
    return scenario.replace(":", "__").replace(",", "_").replace("=", "-")
