"""Quy ước hạt giống (seed) để tách biệt dữ liệu huấn luyện / kiểm định / kiểm tra."""


def train_env_seed(run_seed: int, episode: int) -> int:
    """Seed môi trường cho episode huấn luyện thứ `episode` của run `run_seed`."""
    return 1_000_000 * (run_seed + 1) + episode


VAL_SEEDS = [10_000_000 + i for i in range(3)]          # 3 seed kiểm định


def test_seeds(n_seeds: int = 3, n_episodes: int = 5):
    """3 seed kiểm tra × 5 episode như bài báo; seed thứ i có dạng 20_000_000 + 100·i + j."""
    return [20_000_000 + 100 * i + j for i in range(n_seeds) for j in range(n_episodes)]
