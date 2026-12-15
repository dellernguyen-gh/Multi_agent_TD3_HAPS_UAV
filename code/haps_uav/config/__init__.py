"""Cấu hình: tham số (params.py) và cú pháp kịch bản (scenarios.py)."""
from .params import PAPER_LR, AgentConfig, EnvConfig, algo_defaults
from .scenarios import make_env_config, parse_overrides, scenario_slug

__all__ = ["EnvConfig", "AgentConfig", "PAPER_LR", "algo_defaults",
           "make_env_config", "parse_overrides", "scenario_slug"]
