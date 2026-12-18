# Kết quả mô phỏng

Sinh tự động bởi plot_results.py lúc 2026-12-13 20:33. Chi phí J là trung bình mỗi slot (càng thấp càng tốt), trung bình qua các seed kiểm tra và seed huấn luyện; ± là độ lệch chuẩn qua seed.

## So sánh chính (tải danh định và tải khó, M = 3, K = 20)

| Phương pháp | Danh định | MATD3 thấp hơn | p (Welch) | Tải khó | MATD3 thấp hơn | p (Welch) |
|---|---|---|---|---|---|---|
| MATD3 (đề xuất) | 0.191 ± 0.000 |  |  | 1.794 ± 0.000 |  |  |
| MADDPG | 0.200 ± 0.000 | +4.8% |  | 2.010 ± 0.000 | +10.7% |  |
| MAPPO | 0.386 ± 0.000 | +50.6% |  | 2.111 ± 0.000 | +15.0% |  |
| Fixed position | 0.324 ± 0.022 | +41.2% |  | 2.453 ± 0.041 | +26.9% |  |
| Greedy centroid | 0.295 ± 0.008 | +35.3% |  | 2.424 ± 0.138 | +26.0% |  |
| HAPS-heavy | 0.307 ± 0.010 | +37.9% |  | 2.402 ± 0.045 | +25.3% |  |

Chênh lệch = (J_phương_pháp − J_MATD3) / J_phương_pháp. p < 0.05 nghĩa là khác biệt có ý nghĩa thống kê (cần ≥ 2 seed).

## Bảng 6. Mở rộng MATD3 từ 3 lên 5 UAV (actor: 22,021 tham số, 37 đầu vào)

| Đại lượng (M, K) | 3, 20 | 5, 40 |
|---|---|---|
| Thời gian suy luận mỗi quyết định (ms) | 0.102 | 0.148 |
| Số giá trị gửi về trainer mỗi slot | 129 | 215 |
| Thời gian huấn luyện mỗi episode (s) | 3.76 | – |
| Số lần chiếu mỗi slot | 0.57 | – |

