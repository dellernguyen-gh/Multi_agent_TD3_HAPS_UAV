"""Quy ước hạt giống (seed) để tách biệt dữ liệu huấn luyện / kiểm định / kiểm tra."""


_BLOCK = 1_000_000                                       # mỗi run huấn luyện một khối seed
_VAL_BLOCK, _TEST_BLOCK = 10, 20                         # khối dành riêng cho kiểm định / kiểm tra


def train_env_seed(run_seed: int, episode: int) -> int:
    """Seed môi trường cho episode huấn luyện thứ `episode` của run `run_seed`.

    Run k dùng khối k+1 (seed 1_000_000·(k+1) + episode). Các khối 10 và 20 dành cho
    seed kiểm định và kiểm tra nên được nhảy qua: nhờ vậy run_seed 0–8 giữ nguyên seed
    như trước, còn run_seed ≥ 9 không bao giờ huấn luyện trên dữ liệu kiểm định/kiểm tra."""
    if not 0 <= episode < _BLOCK:
        raise ValueError(f"episode phải trong [0, {_BLOCK}), nhận {episode}")
    block = run_seed + 1
    if block >= _VAL_BLOCK:
        block += 1
    if block >= _TEST_BLOCK:
        block += 1
    return _BLOCK * block + episode


VAL_SEEDS = [_VAL_BLOCK * _BLOCK + i for i in range(3)]          # 3 seed kiểm định


def test_seeds(n_seeds: int = 3, n_episodes: int = 5):
    """3 seed kiểm tra × 5 episode như bài báo; seed thứ i có dạng 20_000_000 + 100·i + j.

    n_episodes phải ≤ 100, nếu không seed của hai seed kiểm tra liền nhau sẽ chồng lên nhau
    (và job_eval không tách được seed kiểm tra của luật cố định theo (s // 100) % 100)."""
    if not 1 <= n_episodes <= 100 or not 1 <= n_seeds <= 100:
        raise ValueError("cần 1 ≤ n_episodes ≤ 100 và 1 ≤ n_seeds ≤ 100")
    return [_TEST_BLOCK * _BLOCK + 100 * i + j for i in range(n_seeds) for j in range(n_episodes)]
