# Kết quả mô phỏng

Sinh tự động bởi plot_results.py lúc 2026-12-16 21:46. Chi phí J là trung bình mỗi slot (càng thấp càng tốt), trung bình qua các seed kiểm tra và seed huấn luyện; ± là độ lệch chuẩn qua seed.

## So sánh chính (tải danh định và tải khó, M = 3, K = 20)

| Phương pháp | Danh định | MATD3 thấp hơn | p (Welch) | Tải khó | MATD3 thấp hơn | p (Welch) |
|---|---|---|---|---|---|---|
| MATD3 (đề xuất) | 0.190 ± 0.005 |  |  | 1.767 ± 0.081 |  |  |
| MADDPG | 0.193 ± 0.003 | +2.0% | 0.209 | 1.814 ± 0.135 | +2.6% | 0.527 |
| MAPPO | 0.210 ± 0.011 | +9.8% | 0.009 | 2.019 ± 0.073 | +12.5% | 0.001 |
| Fixed position | 0.309 ± 0.021 | +38.7% | 0.008 | 2.375 ± 0.074 | +25.6% | 0.000 |
| Greedy centroid | 0.288 ± 0.009 | +34.3% | 0.001 | 2.388 ± 0.039 | +26.0% | 0.000 |
| HAPS-heavy | 0.298 ± 0.006 | +36.4% | 0.000 | 2.310 ± 0.067 | +23.5% | 0.000 |

Chênh lệch = (J_phương_pháp − J_MATD3) / J_phương_pháp. p < 0.05 nghĩa là khác biệt có ý nghĩa thống kê (cần ≥ 2 seed).
Lưu ý: với MATD3/MADDPG/MAPPO, ± là độ lệch chuẩn qua các seed huấn luyện; với luật cố định (không huấn luyện), ± là độ lệch chuẩn qua 3 seed kiểm tra, nên hai loại ± không so sánh trực tiếp với nhau.

## Bảng 3. Chi phí dưới các biến thể kênh (mô hình huấn luyện với kênh danh định)

| Kênh | MATD3 (đề xuất) | MADDPG | MAPPO | Fixed position | Greedy centroid | HAPS-heavy |
|---|---|---|---|---|---|---|
| LoS/NLoS | 0.193 | 0.199 | 0.212 | 0.313 | 0.295 | 0.313 |
| Giao thoa | 0.197 | 0.200 | 0.213 | 0.322 | 0.306 | 0.320 |
| HAPS 3 MHz | 0.220 | 0.233 | 0.275 | 0.310 | 0.290 | 0.308 |

## Bảng 4. MATD3 khi bỏ hoặc thay một thành phần

| Biến thể | Tải danh định | Tải khó | Số lần chiếu/slot (danh định) |
|---|---|---|---|
| MATD3 (đầy đủ) | 0.189 | 1.804 | 1.927 |
| Bỏ twin critics | 0.193 | 1.925 | 2.119 |
| Bỏ làm mượt hành động đích | 0.192 | 1.670 | 2.012 |
| Bỏ cập nhật trễ | 0.197 | 1.745 | 1.908 |
| Bỏ số hạng quá tải (ω1 = 0) | 0.193 | 1.761 | 1.387 |
| Số mũ cố định (g+ ≡ 1) | 0.201 | 1.959 | 2.013 |
| Chia đều tài nguyên | 0.242 | 2.122 | 1.057 |
| Phần thưởng chỉ −J(t) | 0.193 | 1.665 | 2.391 |
| Bỏ phạt sửa vị trí (λC = 0) | 0.198 | 1.783 | 2.603 |

## Bảng 5. MATD3 khi thay đổi giới hạn η_max

| Biến thể | Tải danh định | Tải khó | Số lần chiếu/slot (danh định) |
|---|---|---|---|
| MATD3 (đầy đủ) | 0.189 | 1.804 | 1.927 |
| η_max = 0.6 | 0.197 | 1.829 | 1.095 |
| η_max = 1 (không giới hạn) | 0.201 | 1.973 | 1.646 |

## Bảng 6. Mở rộng MATD3 từ 3 lên 5 UAV (actor: 22,021 tham số, 37 đầu vào)

| Đại lượng (M, K) | 3, 20 | 5, 40 |
|---|---|---|
| Thời gian suy luận mỗi quyết định (ms) | 0.111 | 0.090 |
| Số giá trị gửi về trainer mỗi slot | 129 | 215 |
| Thời gian huấn luyện mỗi episode (s) | 9.63 | 17.31 |
| Số lần chiếu mỗi slot | 1.52 | 1.52 |

