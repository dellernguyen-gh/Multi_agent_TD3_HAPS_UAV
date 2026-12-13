"""Điều phối các thí nghiệm của bài báo (Hình 3–4, Bảng 3–6)."""
from .jobs import job_eval, job_train
from .planner import ALL_EXPERIMENTS, plan, run_dir

__all__ = ["plan", "run_dir", "job_train", "job_eval", "ALL_EXPERIMENTS"]
