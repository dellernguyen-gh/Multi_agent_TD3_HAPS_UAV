"""Phân tích độ nhạy theo tham số hệ thống (mở rộng ngoài bài báo).

Ý tưởng: lấy các policy đã huấn luyện ở kịch bản danh định (không huấn luyện lại),
rồi đánh giá chúng khi thay đổi MỘT tham số vật lý của hệ thống. Cách làm này cho biết
  (1) hệ thống nhạy với tài nguyên nào nhất (CPU UAV, băng thông HAPS, CPU thiết bị...);
  (2) policy học được có bền vững khi môi trường lệch khỏi điều kiện huấn luyện không.
"""
from __future__ import annotations

import glob
import os

from ..algorithms import RulePolicy
from ..config import make_env_config
from ..environment import HapsUavEnv
from ..training import evaluate, load_policy, test_seeds

# Mỗi phép quét: tên -> (khóa trong EnvConfig, các giá trị, hệ số đổi đơn vị để vẽ, nhãn trục)
SWEEPS = {
    "F_m": ("F_m", [4e9, 6e9, 8e9, 10e9, 12e9], 1e-9, "CPU mỗi UAV F_m (GHz)"),
    "B_h": ("B_h", [2e6, 4e6, 8e6, 12e6, 16e6], 1e-6, "Băng thông HAPS B_h (MHz)"),
    "f_loc": ("f_loc", [0.3e9, 0.6e9, 1.0e9, 1.5e9], 1e-9, "CPU thiết bị f_loc (GHz)"),
    "H_h": ("H_h", [15e3, 20e3, 25e3, 30e3], 1e-3, "Độ cao HAPS H_h (km)"),
    "speed": ("user_speed_max", [0.0, 1.5, 5.0, 10.0], 1.0, "Vận tốc tối đa thiết bị (m/s)"),
}
DEFAULT_METHODS = ["matd3", "maddpg", "fixed", "centroid", "haps_heavy"]


def sensitivity_jobs(runs_root, sweeps=None, methods=None, n_eps=2):
    """Liệt kê các lượt đánh giá: (tên quét, giá trị, phương pháp, thư mục run hoặc None)."""
    jobs = []
    for name in sweeps or SWEEPS:
        key, values, _, _ = SWEEPS[name]
        for v in values:
            for m in methods or DEFAULT_METHODS:
                if m in RulePolicy.PARAMS:
                    jobs.append({"sweep": name, "key": key, "value": v, "method": m, "run": None, "n_eps": n_eps})
                else:
                    for d in sorted(glob.glob(os.path.join(runs_root, "nominal", m, "seed*"))):
                        if os.path.exists(os.path.join(d, "best.pt")):
                            jobs.append({"sweep": name, "key": key, "value": v, "method": m, "run": d, "n_eps": n_eps})
    return jobs


def run_sensitivity_job(job):
    """Đánh giá một phương pháp tại một giá trị tham số. Trả về một dòng kết quả."""
    import torch
    torch.set_num_threads(1)          # mỗi tiến trình 1 luồng, tránh tranh chấp CPU
    over = {job["key"]: job["value"]}
    seeds = test_seeds(3, job["n_eps"])
    if job["run"] is None:
        cfg = make_env_config("nominal", **over)
        pol = RulePolicy(job["method"], HapsUavEnv(cfg))
        seed_tag = "rule"
    else:
        pol, cfg = load_policy(job["run"], "nominal", env_over=over)
        seed_tag = os.path.basename(job["run"])
    res = evaluate(pol, cfg, seeds)
    return {"sweep": job["sweep"], "value": job["value"], "method": job["method"], "seed": seed_tag, **res}
