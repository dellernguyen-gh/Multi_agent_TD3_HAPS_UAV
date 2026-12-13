"""Sinh nhiệm vụ tính toán τ_k(t) = {D_k, c_k, T_k^max} cho mỗi thiết bị ở mỗi slot."""
import numpy as np

from ..config import EnvConfig


def generate_tasks(K: int, cfg: EnvConfig, rng: np.random.Generator):
    """Tải danh định: rút đều trong khoảng của Bảng 2. Tải khó / quét: giá trị cố định.

    Trả về (D, c, Tmax): kích thước (bit), mật độ chu kỳ (chu kỳ/bit), hạn chót (s).
    """
    D, cyc, Tm = cfg.task_values()
    D = np.full(K, D) if D is not None else rng.uniform(*cfg.D_range, K)
    c = np.full(K, cyc) if cyc is not None else rng.uniform(*cfg.c_range, K)
    Tmax = np.full(K, Tm) if Tm is not None else rng.uniform(*cfg.Tmax_range, K)
    return D, c, Tmax
