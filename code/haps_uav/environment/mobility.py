"""Di chuyển của UAV và thiết bị mặt đất.

UAV: công thức (1), (15)–(18) – giới hạn vận tốc, cắt vào vùng phục vụ, co theo
năng lượng pin còn lại, sửa từng cặp để giữ khoảng cách an toàn d_min.
Thiết bị: mô hình đi ngẫu nhiên [GIẢ ĐỊNH], vận tốc ≤ 1.5 m/s.
"""
import numpy as np

from ..config import EnvConfig


def initial_uav_positions(cfg: EnvConfig, center):
    """[GIẢ ĐỊNH] UAV bắt đầu cách đều trên đường tròn bán kính init_radius·L quanh tâm."""
    M = cfg.M
    ang = 2 * np.pi * np.arange(M) / M + np.pi / 2
    r = cfg.init_radius * cfg.L
    return center + r * np.stack([np.cos(ang), np.sin(ang)], axis=1)


def move_uavs(q_old, energy, dx, dy, cfg: EnvConfig, rng):
    """Áp dụng lệnh dịch chuyển (δx, δy) ∈ [-1, 1]² cho mọi UAV.

    Trả về (vị trí mới, pin còn lại, số lần chiếu/sửa N_rep, năng lượng bay mỗi UAV).
    """
    M = len(q_old)
    cmd = q_old + cfg.V_max * cfg.dt * np.stack([dx, dy], axis=1)          # (21)
    # Cắt vào vùng phục vụ Π(.) – mỗi UAV bị cắt tính là 1 lần chiếu
    clipped = np.clip(cmd, 0.0, cfg.L)
    n_rep = int(np.sum(np.any(np.abs(clipped - cmd) > 1e-9, axis=1)))
    # Co độ dời theo pin còn lại; UAV hết pin đứng yên (hover) và vẫn phục vụ
    disp = clipped - q_old
    dist = np.linalg.norm(disp, axis=1)
    max_dist = energy / cfg.rho_fly
    scale = np.where(dist > max_dist, max_dist / np.maximum(dist, 1e-12), 1.0)
    q_new = q_old + disp * scale[:, None]
    # Đếm số cặp vi phạm d_min, rồi sửa: đẩy đối xứng hai UAV ra xa nhau.
    # UAV đã hết pin không thể bay nên đứng yên; UAV còn lại tự né toàn bộ khoảng thiếu.
    # (Với tham số Bảng 2, mỗi trục dời tối đa V_max·Δt nên một slot bay tối đa 25√2 ≈ 35,4 m,
    # một episode tốn tối đa ϱ·25√2·T ≈ 56,6 kJ < 250 kJ nên trường
    # hợp hết pin không xảy ra; xử lý này chỉ để mô hình nhất quán khi đổi tham số.)
    stuck = max_dist <= 1e-9
    viol = sum(np.linalg.norm(q_new[i] - q_new[j]) < cfg.d_min
               for i in range(M) for j in range(i + 1, M))
    for _ in range(20):
        ok = True
        for i in range(M):
            for j in range(i + 1, M):
                diff = q_new[i] - q_new[j]
                d = np.linalg.norm(diff)
                if d < cfg.d_min - 1e-6:
                    if stuck[i] and stuck[j]:
                        continue                  # cả hai hết pin: không thể sửa
                    ok = False
                    u = diff / d if d > 1e-9 else rng.normal(size=2)
                    u = u / np.linalg.norm(u)
                    shift = (cfg.d_min - d) / 2 + 1e-3
                    if stuck[i]:
                        q_new[j] -= u * (2 * shift)
                    elif stuck[j]:
                        q_new[i] += u * (2 * shift)
                    else:                          # trường hợp thường: như trước, mỗi bên một nửa
                        q_new[i] += u * shift
                        q_new[j] -= u * shift
        q_new = np.clip(q_new, 0.0, cfg.L)
        if ok:
            break
    n_rep += int(viol)
    # Năng lượng bay E_fly = ϱ · ‖q(t+1) − q(t)‖
    e_fly = np.minimum(cfg.rho_fly * np.linalg.norm(q_new - q_old, axis=1), energy)
    return q_new, energy - e_fly, n_rep, e_fly


def random_velocities(n: int, cfg: EnvConfig, rng):
    """Vận tốc ngẫu nhiên: độ lớn đều trong [0, v_max], hướng đều trong [0, 2π)."""
    sp = rng.uniform(0, cfg.user_speed_max, n)
    th = rng.uniform(0, 2 * np.pi, n)
    return np.stack([sp * np.cos(th), sp * np.sin(th)], axis=1)


def move_users(w, w_dot, cfg: EnvConfig, rng):
    """[GIẢ ĐỊNH] Giữ vận tốc, đổi hướng với xác suất 0.1 mỗi slot, phản xạ tại biên."""
    w, w_dot = w.copy(), w_dot.copy()
    change = rng.random(len(w)) < 0.1
    if change.any():
        w_dot[change] = random_velocities(int(change.sum()), cfg, rng)
    w = w + w_dot * cfg.dt
    for d in range(2):
        low = w[:, d] < 0
        high = w[:, d] > cfg.L
        w[low, d] = -w[low, d]
        w[high, d] = 2 * cfg.L - w[high, d]
        w_dot[low | high, d] *= -1
    return w, w_dot
