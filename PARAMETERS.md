# Tham số mô phỏng và các giả định

Tất cả tham số trong **Bảng 2** của bài báo được dùng nguyên vẹn (xem `code/haps_uav/config/params.py`).
Bảng dưới đây liệt kê những điểm bài báo **không nêu rõ**, cùng giá trị mà mã nguồn này chọn.
Khi báo cáo, nên nói rõ đây là lựa chọn của người tái hiện, không phải của tác giả.

## 1. Tham số lấy từ bài báo (Bảng 2 và Mục 4)

| Nhóm | Tham số | Giá trị |
|---|---|---|
| Kịch bản | Vùng, số UAV M, số thiết bị K | 1000 m × 1000 m, 3, 20 |
| Độ cao | H_u, H_h | 100 m, 20 km |
| Tính toán | f_loc, F_m, F_h | 0.6, 8, 35 GHz |
| Băng thông | B_m, B_h | 3, 8 MHz |
| Nhiệm vụ | D_k; c_k; T_max | [0.25, 1.2] Mb; [600, 1400] chu kỳ/bit; [0.6, 2.0] s |
| Tải khó | D, c, T_max | 1.2 Mb, 1400 chu kỳ/bit, 0.6 s |
| Kênh | p_k, β0, N0 | 0.2 W, 1e-3, 4e-21 W/Hz |
| | α_m, α_h, κ | 2.2, 2.0, 1e-28 |
| UAV | V_max, d_min | 25 m/s, 30 m |
| | E0_m, ϱ | 250 kJ, 8 J/m |
| | Bán kính phủ sóng | 420 m |
| Thiết bị | Vận tốc | ≤ 1.5 m/s |
| Decision map | N_o; g_min, g_max | 8; 0.5, 2 |
| | ω0, ω1, η_max | 0.25, 0.45, 0.85 |
| | ρ_out, g_h+, u_idle | 0.85, 1, 0.35 |
| Chi phí | α, β, γ; T0, E0 | 1, 0.08, 2; 2 s, 1 J |
| Phần thưởng | λ_F, λ_C, λ_I | 2e-5, 0.05, 0.005 |
| Thời gian | Δt; slot/episode; số episode | 1 s; 200; 1000 |
| Học | γ_d, τ, batch | 0.99, 0.001, 16 |
| | Bộ nhớ, nhiễu khám phá | 3e5, 0.3 → 0.03 |
| | σ, c, n_d (TD3) | 0.2, 0.4, 2 |
| | Actor, critic | 2 × 128, 2 × 256 |
| | Tốc độ học | MATD3 1e-4, MADDPG 5e-5, MAPPO 2e-5 |
| MAPPO | clip, GAE λ, epoch, rollout | 0.2, 0.95, 10, 5 episode |
| Biến thể kênh | a, b, χ, ψ | 9.61, 0.16, 20 dB, −30 dB |
| HAPS hạn chế | B_h | 3 MHz |
| Kiểm định | | mỗi 25 episode, 3 seed kiểm định, giữ checkpoint tốt nhất |
| Kiểm tra | | 3 seed kiểm tra × 5 episode |

Kiểm tra chéo: với N_o = 8 quan sát có 5 + 4·8 = **37** đầu vào và actor có đúng
**22.021** tham số, khớp với Bảng 6 của bài báo (`tests/test_env.py` kiểm tra điều này).

## 2. Giả định của người tái hiện

| # | Điểm bài báo không nêu | Lựa chọn trong mã | Vị trí (trong `code/haps_uav/`) |
|---|---|---|---|
| 1 | Vị trí ban đầu của UAV | Cách đều trên đường tròn bán kính 0.25·L quanh tâm | `environment/mobility.py` |
| 2 | Mô hình di chuyển thiết bị | Vận tốc ngẫu nhiên ≤ 1.5 m/s, đổi hướng với xác suất 0.1 mỗi slot, phản xạ ở biên | `environment/mobility.py` |
| 3 | Thứ tự di chuyển và phục vụ trong một slot | UAV di chuyển trước, sau đó phục vụ thiết bị ở vị trí mới | `environment/env.py` |
| 4 | Cách sửa vi phạm khoảng cách an toàn | Đẩy đối xứng hai UAV ra xa nhau dọc đường nối, lặp tối đa 20 lần | `environment/mobility.py` |
| 5 | Cách đếm N_rep | Số UAV bị cắt ở biên + số cặp UAV vi phạm d_min | `environment/mobility.py` |
| 6 | Thiết bị gây giao thoa (biến thể giao thoa) | Các thiết bị đang gửi dữ liệu tới UAV khác | `environment/channel.py` |
| 7 | Khởi động (warm-up) MATD3/MADDPG | 1000 bước đầu dùng hành động ngẫu nhiên đều, sau đó mới cập nhật | `config/params.py` (`warmup_steps`) |
| 8 | Số bước gradient mỗi bước môi trường | 1 | `config/params.py` (`updates_per_step`) |
| 9 | Cờ kết thúc d | d = 1 ở slot cuối của episode | `training/trainer.py` |
| 10 | Nhiễu khám phá | Gaussian, giảm tuyến tính 0.3 → 0.03 theo episode | `training/trainer.py` |
| 11 | MAPPO: số minibatch, độ lệch chuẩn ban đầu, hệ số entropy, giá trị, cắt gradient | 4; ≈ 0.5; 0; 0.5; 0.5 | `config/params.py` |
| 12 | Hành vi luật Greedy centroid | Bay thẳng (tối đa V_max·Δt) về tâm các thiết bị gần UAV đó nhất | `algorithms/rule_based.py` |
| 13 | Các điểm quét ở Hình 4(a), 4(b) | D ∈ {0.4, 0.8, 1.2} Mb; c ∈ {600, 800, 1000, 1200, 1400} | `experiments/registry.py` |
| 14 | Tải khi đánh giá theo K (Hình 4d) | Tải danh định, mô hình huấn luyện với K = 20 | `experiments/registry.py` |
| 15 | Chuẩn hoá quan sát D, T_max | Chia cho đầu trên của khoảng (1.2 Mb, 2.0 s), cả khi quét | `environment/observation.py` |

Bài báo cũng quét tốc độ học {3e-4, 1e-4, 5e-5, 2e-5} rồi mới chọn. Mã này dùng luôn
tốc độ học đã chọn; muốn quét lại thì chạy `train.py --lr ...` với từng giá trị.

Vì có các giả định trên, con số tuyệt đối sẽ không trùng khít với bài báo; điều cần
so sánh là **xu hướng** (thứ hạng giữa các phương pháp, hình dạng đường cong).
