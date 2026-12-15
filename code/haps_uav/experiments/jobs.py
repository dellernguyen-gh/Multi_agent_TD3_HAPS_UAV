"""Công việc con chạy trong từng tiến trình: huấn luyện một run, đánh giá một run/luật."""
from __future__ import annotations

import os
import time

from .registry import RULES

def job_train(spec):
    """Huấn luyện một run; bỏ qua nếu đã có final.pt (cho phép chạy tiếp khi bị ngắt).

    best.pt được lưu ngay trong lúc huấn luyện, nên run bị ngắt giữa chừng cũng có best.pt;
    chỉ final.pt mới cho biết run đã huấn luyện đủ số episode."""
    from ..training import train
    d = spec["dir"]
    if os.path.exists(os.path.join(d, "final.pt")) and not spec["force"]:
        return f"bỏ qua (đã có): {d}"
    t = time.time()
    train(spec["algo"], spec["scenario"], spec["seed"], spec["episodes"], d,
          env_over=spec["env_over"], agent_over=spec["agent_over"],
          eval_every=spec["eval_every"], verbose=spec["verbose"])
    return f"xong {d} trong {(time.time() - t) / 60:.1f} phút"


def job_eval(spec):
    """Đánh giá một run (hoặc một luật) trên một kịch bản. Trả về danh sách dòng kết quả."""
    from ..algorithms import RulePolicy
    from ..config import make_env_config
    from ..environment import HapsUavEnv
    from ..training import evaluate, is_trained, load_policy, test_seeds
    import torch
    torch.set_num_threads(1)          # mỗi tiến trình 1 luồng, tránh tranh chấp CPU
    rows = []
    base = {"experiment": spec["exp"], "train_scenario": spec["train_scenario"],
            "eval_scenario": spec["eval_scenario"], "method": spec["method"]}
    if spec["method"] in RULES:
        env_cfg = make_env_config(spec["eval_scenario"])
        pol = RulePolicy(spec["method"], HapsUavEnv(env_cfg))
        # với luật: độ lệch chuẩn tính qua 3 seed kiểm tra
        for i in range(3):
            seeds = [s for s in test_seeds(3, spec["test_eps"]) if (s // 100) % 100 == i]
            rows.append({**base, "seed": i, **evaluate(pol, env_cfg, seeds)})
    else:
        if not is_trained(spec["dir"]):       # bỏ qua run chưa huấn luyện xong
            return []
        pol, env_cfg = load_policy(spec["dir"], spec["eval_scenario"])
        res = evaluate(pol, env_cfg, test_seeds(3, spec["test_eps"]))
        rows.append({**base, "seed": spec["seed"], **res})
    return rows
