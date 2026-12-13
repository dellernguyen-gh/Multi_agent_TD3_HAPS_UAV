"""Tạo agent theo tên thuật toán."""
from ..config import AgentConfig, algo_defaults
from .mappo import MAPPO
from .matd3 import MATD3
from .rule_based import RulePolicy

LEARNED = ("matd3", "maddpg", "mappo")
RULES = tuple(RulePolicy.PARAMS)          # fixed, centroid, haps_heavy


def build_agent_config(algo, lr=None, **over) -> AgentConfig:
    """Cấu hình agent: mặc định của bài báo cho từng thuật toán, rồi ghi đè."""
    kw = algo_defaults(algo) if algo in LEARNED else {"algo": algo}
    if lr is not None:
        kw["lr"] = lr
    kw.update(over)
    return AgentConfig(**kw)


def make_agent(algo, env, agent_cfg: AgentConfig, seed=0):
    if algo in ("matd3", "maddpg"):          # MADDPG = MATD3 tắt 3 cơ chế TD3
        return MATD3(env.M, env.obs_dim, env.act_dim, agent_cfg, seed)
    if algo == "mappo":
        return MAPPO(env.M, env.obs_dim, env.act_dim, agent_cfg, seed)
    if algo in RULES:
        return RulePolicy(algo, env)
    raise ValueError(f"Thuật toán không hợp lệ: {algo}")
