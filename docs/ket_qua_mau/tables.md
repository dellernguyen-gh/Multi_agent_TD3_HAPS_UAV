# Kết quả mô phỏng

Sinh tự động bởi plot_results.py lúc 2026-12-13 08:07. Chi phí J là trung bình mỗi slot (càng thấp càng tốt), trung bình qua các seed kiểm tra và seed huấn luyện; ± là độ lệch chuẩn qua seed.

## So sánh chính (tải danh định và tải khó, M = 3, K = 20)

| Phương pháp | Danh định | MATD3 thấp hơn | p (Welch) | Tải khó | MATD3 thấp hơn | p (Welch) |
|---|---|---|---|---|---|---|
| MATD3 (đề xuất) | 0.188 ± 0.004 |  |  | 1.691 ± 0.009 |  |  |
| MADDPG | 0.197 ± 0.005 | +4.4% | 0.225 | 1.838 ± 0.048 | +8.0% | 0.135 |
| MAPPO | 0.307 ± 0.041 | +38.7% | 0.150 | 2.092 ± 0.099 | +19.2% | 0.107 |
| Fixed position | 0.324 ± 0.022 | +42.0% | 0.006 | 2.453 ± 0.041 | +31.1% | 0.000 |
| Greedy centroid | 0.295 ± 0.008 | +36.2% | 0.000 | 2.424 ± 0.138 | +30.2% | 0.011 |
| HAPS-heavy | 0.307 ± 0.010 | +38.7% | 0.001 | 2.402 ± 0.045 | +29.6% | 0.001 |

Chênh lệch = (J_phương_pháp − J_MATD3) / J_phương_pháp. p < 0.05 nghĩa là khác biệt có ý nghĩa thống kê (cần ≥ 2 seed).

## Bảng 3. Chi phí dưới các biến thể kênh (mô hình huấn luyện với kênh danh định)

| Kênh | MATD3 (đề xuất) | MADDPG | MAPPO | Fixed position | Greedy centroid | HAPS-heavy |
|---|---|---|---|---|---|---|
| LoS/NLoS | 0.193 | 0.203 | 0.303 | 0.324 | 0.302 | 0.315 |
| Giao thoa | 0.194 | 0.205 | 0.310 | 0.338 | 0.312 | 0.328 |
| HAPS 3 MHz | 0.228 | 0.232 | 0.325 | 0.325 | 0.296 | 0.316 |

## Bảng 6. Mở rộng MATD3 từ 3 lên 5 UAV (actor: 22,021 tham số, 37 đầu vào)

| Đại lượng (M, K) | 3, 20 | 5, 40 |
|---|---|---|
| Thời gian suy luận mỗi quyết định (ms) | 0.032 | 0.030 |
| Số giá trị gửi về trainer mỗi slot | 129 | 215 |
| Thời gian huấn luyện mỗi episode (s) | 2.73 | 4.81 |
| Số lần chiếu mỗi slot | 2.25 | 1.61 |

