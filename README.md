# Mô phỏng MATD3 cho điện toán biên trên không nhiều UAV có HAPS hỗ trợ

Mã nguồn Python (PyTorch) tái hiện bài báo:

> T.-H. Nguyen, H. T. Nguyen, V. N. Q. Bao, L. V. Nguyen, L. Park,
> "Multi-agent TD3 for HAPS-assisted Multi-UAV aerial edge computing",
> *ICT Express* 12 (2026) 1521–1526. doi: [10.1016/j.icte.2026.10.009](https://doi.org/10.1016/j.icte.2026.10.009)

Đây là bản **tái hiện độc lập** dựa trên nội dung bài báo, không phải mã gốc của tác giả.
Những chỗ bài báo không nêu rõ đều được ghi lại trong [PARAMETERS.md](PARAMETERS.md).

---

## 1. Bài toán được mô phỏng

Một vùng 1000 m × 1000 m có **K = 20 thiết bị IoT** di chuyển chậm, **M = 3 UAV** làm máy chủ
biên (bay ở 100 m) và **1 HAPS** (trạm trên tầng bình lưu, 20 km) ở trên tâm vùng. Mỗi giây
(một *slot*), mỗi thiết bị sinh một nhiệm vụ (kích thước D, số chu kỳ/bit c, hạn chót T_max)
và **chia nhiệm vụ làm ba phần chạy song song**: tự xử lý, gửi lên UAV gần nhất, gửi lên HAPS.

Mục tiêu là giảm **chi phí hệ thống** mỗi slot (công thức 10 của bài báo):

```
J(t) = (1/K) Σ_k [ 1·T_k/2s  +  0.08·E_k/1J  +  2·1{T_k > T_max} ]
        độ trễ        năng lượng thiết bị    phạt trễ hạn
```

Mỗi UAV là một **tác tử** học tăng cường. Ở mỗi slot nó chỉ nhìn quan sát cục bộ
(vị trí, pin, tải, 8 thiết bị gần nhất – 37 số) và chọn **5 số** trong [-1, 1]:

| Hành động | Ý nghĩa |
|---|---|
| δx, δy | dịch chuyển UAV (tối đa 25 m/s) |
| u | tỉ lệ offload ρ của các thiết bị thuộc UAV |
| h | tỉ lệ phần offload gửi tiếp lên HAPS η |
| g | số mũ ưu tiên CPU: g > 1 dồn CPU cho nhiệm vụ gấp |

Một **bản đồ quyết định** tất định đổi 5 số đó thành vị trí hợp lệ (trong vùng, cách nhau ≥ 30 m,
đủ pin), tỉ lệ offload của từng thiết bị, và cách chia CPU/băng thông tại UAV và HAPS theo nhu cầu.
Nhờ vậy kích thước hành động không phụ thuộc K.

**MATD3** = MADDPG (critic tập trung, actor phi tập trung) + 3 cơ chế của TD3:
hai critic lấy min, làm mượt hành động đích bằng nhiễu, cập nhật actor trễ (mỗi 2 bước).

Các phương án so sánh: **MADDPG**, **MAPPO**, và 3 luật cố định **Fixed position**,
**Greedy centroid**, **HAPS-heavy**.

## 2. Cấu trúc thư mục

Toàn bộ mã nguồn nằm trong thư mục `code/`, gom theo tính năng. Mỗi thư mục con trong
`code/haps_uav/` là một khối của bài toán. Mọi lệnh ở mục 3–4 chạy **từ bên trong `code/`**.

```
code/                     TOÀN BỘ MÃ NGUỒN
├── haps_uav/
│   ├── config/                 CẤU HÌNH
│   │   ├── params.py             toàn bộ tham số Bảng 2 (EnvConfig, AgentConfig)
│   │   └── scenarios.py          cú pháp kịch bản "hard:D=0.8", "nominal:M=5,K=40,L=1291"
│   ├── environment/            MÔ HÌNH HỆ THỐNG (Mục 2 của bài báo)
│   │   ├── env.py                lớp HapsUavEnv: điều phối 1 time slot (reset/step)
│   │   ├── tasks.py              sinh nhiệm vụ D, c, T_max
│   │   ├── mobility.py           di chuyển UAV (1),(15)–(18) và thiết bị
│   │   ├── decision_map.py       bản đồ quyết định (21)–(26): offload, chia CPU/băng thông
│   │   ├── channel.py            tốc độ truyền (3)–(4), biến thể LoS/NLoS và giao thoa
│   │   ├── computation.py        độ trễ, năng lượng (5)–(9), chi phí J (10), phần thưởng (27)
│   │   └── observation.py        quan sát cục bộ 37 chiều (19)
│   ├── algorithms/             THUẬT TOÁN (Mục 3)
│   │   ├── matd3.py              MATD3; tắt 3 cơ chế TD3 => MADDPG
│   │   ├── mappo.py              MAPPO
│   │   ├── rule_based.py         3 luật cố định
│   │   ├── networks.py           mạng actor (2×128) và critic (2×256)
│   │   ├── replay_buffer.py      bộ nhớ phát lại
│   │   └── factory.py            tạo agent theo tên
│   ├── training/               HUẤN LUYỆN VÀ ĐÁNH GIÁ
│   │   ├── trainer.py            vòng lặp huấn luyện, kiểm định, lưu best.pt
│   │   ├── evaluator.py          đánh giá không nhiễu, tải mô hình
│   │   └── seeds.py              tách seed huấn luyện / kiểm định / kiểm tra
│   ├── experiments/            THÍ NGHIỆM (Mục 4)
│   │   ├── registry.py           các kịch bản, điểm quét, biến thể cắt bỏ
│   │   ├── planner.py            lập danh sách công việc
│   │   └── jobs.py               công việc huấn luyện / đánh giá trong từng tiến trình
│   ├── visualization/          HÌNH VÀ BẢNG
│   │   ├── style.py              màu, marker, nhãn tiếng Việt
│   │   ├── data.py               đọc results/*.csv, Welch t-test
│   │   ├── figures.py            Hình 3, Hình 4, hình quỹ đạo
│   │   └── tables.py             bảng so sánh, Bảng 3–6
│   └── analysis/               PHÂN TÍCH MỞ RỘNG (ngoài bài báo)
│       ├── sensitivity.py        quét CPU UAV, băng thông HAPS, CPU thiết bị, độ cao HAPS, vận tốc
│       ├── behaviour.py          phân rã chi phí, ghi hành vi chính sách từng slot
│       └── plots.py              hình A1–A4
├── train.py              Lệnh: huấn luyện 1 thuật toán trên 1 kịch bản
├── evaluate.py           Lệnh: đánh giá mô hình hoặc luật trên kịch bản bất kỳ
├── run_experiments.py    Lệnh: chạy hàng loạt mọi thí nghiệm, song song
├── plot_results.py       Lệnh: vẽ hình và lập bảng
├── run_analysis.py       Lệnh: phân tích mở rộng (độ nhạy, phân rã chi phí, phân bố độ trễ, hành vi)
├── tests/test_env.py     Kiểm tra ràng buộc và kích thước mạng
├── ve_so_do/             Vẽ sơ đồ, mindmap, hình minh hoạ chứng minh (ghi PNG vào bao_cao/so_do/)
│   ├── ve_so_do.py
│   └── ve_hinh_chung_minh.py
├── requirements.txt      Thư viện cần cài
├── results/              KẾT QUẢ ĐẦY ĐỦ: CSV kết quả kiểm tra của mọi nhóm thí nghiệm (1000 episode)
├── figures/              Hình 3–5 và tables.md (Bảng so sánh, Bảng 3–6) từ kết quả đầy đủ
├── runs/                 Mô hình đã huấn luyện của lần chạy đầy đủ (config, metrics, val, best.pt, final.pt)
└── ket_qua_mau/          Hình, bảng và CSV mẫu từ một lần chạy ngắn (cả phân tích mở rộng, cắt bỏ)

sao_luu_tien_trinh/ Sao lưu tiến trình: nhật ký chạy đầy đủ (run_log.txt), chạy thử nhanh, chạy rút gọn Bảng 4–5
                    (250 episode, 1 seed), bản báo cáo/bài IEEE trước khi cập nhật (gồm bản IEEE tiếng Việt),
                    các chương LaTeX của bản báo cáo dài 13-12 (bao_cao_day_du_13-12/, số liệu chạy mẫu 150 episode)
bao_cao/            BÁO CÁO: bao_cao.docx, bao_cao.pdf (số liệu đầy đủ), tai_lieu.bib;
                    hinh/ (hình trong báo cáo), so_do/ (sơ đồ, mindmap; bản tiếng Anh trong so_do/en/),
                    tai_lieu/Tong_hop_toan_bo.docx (giải thích toàn bộ dự án, mỗi phần có hình/sơ đồ; số liệu lần chạy đầy đủ)
ieee/               Bài tóm tắt theo chuẩn IEEE bằng tiếng Anh (ieee_paper.tex, ieee_paper.pdf), hình chữ tiếng Anh trong ieee/hinh/
PARAMETERS.md       Toàn bộ tham số và các giả định
```

## 3. Cài đặt

Cần Python ≥ 3.9. Không cần GPU (bài báo cũng huấn luyện trên 1 lõi CPU).

```bash
git clone https://github.com/dellernguyen-gh/Multi_agent_TD3_HAPS_UAV.git
cd Multi_agent_TD3_HAPS_UAV/code
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python tests/test_env.py          # in ra "Tất cả kiểm tra đều đạt."
```

## 4. Chạy mô phỏng

### 4.1. Thử nhanh một thuật toán (khoảng 5–10 phút)

```bash
python train.py --algo matd3 --scenario nominal --episodes 150
```

Mỗi 25 episode chương trình in chi phí kiểm định (`val_cost`); cuối cùng in kết quả trên
các seed kiểm tra. Mỗi episode mất khoảng 2–3 giây.

### 4.2. Chạy các thí nghiệm của bài báo rồi vẽ hình

```bash
# Bản nhanh (60 episode, 1 seed) cho nhóm so sánh chính – vài chục phút
python run_experiments.py --exp main --preset quick --workers 4
python plot_results.py
```

Hình và bảng nằm trong thư mục `figures/`. `--workers` là số tiến trình chạy song song
(nên bằng số lõi CPU trừ 1).

Các nhóm thí nghiệm (`--exp`):

| Nhóm | Tương ứng trong bài báo | Ghi chú |
|---|---|---|
| `main` | Hình 3, Hình 4(c) với M=3, các con số so sánh chính | tải danh định và tải khó |
| `sweep` | Hình 4(a), 4(b) | quét D và c từ tải khó |
| `swarm` | Hình 4(c) với M=5, Bảng 6 | 5 UAV, 40 thiết bị, vùng 1291 m |
| `devices` | Hình 4(d) | đánh giá mô hình K=20 với K=10, 30, 40 |
| `channel` | Bảng 3 | LoS/NLoS, giao thoa, HAPS 3 MHz |
| `ablation` | Bảng 4 | bỏ từng thành phần của MATD3 |
| `etacap` | Bảng 5 | η_max = 0.6 và 1 |
| `all` | tất cả | |

Có thể đặt số episode và seed tuỳ ý thay cho preset:

```bash
python run_experiments.py --exp main channel devices --episodes 300 --seeds 3 --workers 6
```

**Chạy đúng như bài báo** (1000 episode, 5 seed, 3 seed cho ablation) rất tốn thời gian:
`--exp all --preset full` có 195 run huấn luyện. Trên laptop 4 nhân (Intel i7-1065G7), mỗi run
mất khoảng 2–3 giờ và cả bộ mất khoảng 4–5 ngày (kết quả trong `code/results/` được chạy như vậy,
nhật ký ở `sao_luu_tien_trinh/run_log.txt`).

```bash
python run_experiments.py --exp all --preset full --workers 4
python plot_results.py
```

Nếu bị ngắt giữa chừng, chạy lại đúng lệnh cũ: các run đã có `final.pt` (đã huấn luyện đủ
số episode) sẽ được bỏ qua; run dở dang (chỉ có `best.pt`) được huấn luyện lại từ đầu và
không được đưa vào đánh giá.

### 4.3. Lệnh lẻ hữu ích

```bash
# Huấn luyện ở tải khó, hoặc với một điểm quét
python train.py --algo matd3 --scenario hard --episodes 300
python train.py --algo maddpg --scenario "hard:D=0.8" --episodes 300

# Biến thể cắt bỏ (Bảng 4)
python train.py --algo matd3 --agent twin_critics=false --tag matd3_no_twin
python train.py --algo matd3 --env equal_split=true --tag matd3_equal_split

# Đánh giá một mô hình đã huấn luyện trên kịch bản khác
python evaluate.py --run runs/nominal/matd3/seed0 --scenario "nominal:channel=los"
python evaluate.py --run runs/nominal/matd3/seed0 --scenario "nominal:K=40"
python evaluate.py --rule centroid --scenario hard
```

**Cú pháp kịch bản**: `nominal` hoặc `hard`, có thể thêm `:khoá=giá_trị,...` để ghi đè bất kỳ
tham số nào trong `EnvConfig` (ví dụ `nominal:M=5,K=40,L=1291`, `hard:c=1000`,
`nominal:B_h=3e6`, `nominal:channel=interference`). `D` tính bằng Mbit.

### 4.4. Phân tích mở rộng (sau khi đã có mô hình tải danh định)

```bash
python run_analysis.py --workers 4
```

Dùng lại các mô hình trong `runs/nominal/` (không huấn luyện lại), ghi
`results/analysis_{sensitivity,decomposition,behaviour}.csv` và hình A1–A4 vào `figures/analysis/`.

Hình có chữ tiếng Anh (dùng cho bài IEEE), chỉ vẽ lại từ kết quả có sẵn:

```bash
python plot_results.py --lang en --out figures/en
python run_analysis.py --plots-only --lang en --out figures/analysis/en
python ve_so_do/ve_so_do.py --lang en      # sơ đồ -> bao_cao/so_do/en/
```

### 4.5. Biên dịch báo cáo LaTeX

Bài IEEE (tiếng Anh) dùng XeLaTeX và BibTeX cho tài liệu tham khảo (`tai_lieu.bib`, kiểu `IEEEtran`). Trên Overleaf: Menu → Compiler → XeLaTeX; Overleaf tự chạy BibTeX.

```bash
cd ../ieee && xelatex ieee_paper.tex && bibtex ieee_paper && xelatex ieee_paper.tex && xelatex ieee_paper.tex
```

Mỗi mục, hình và bảng đều có trích dẫn; chú thích hình/bảng ghi rõ "Nguồn:" (bài báo gốc, tài liệu nền tảng, hoặc mô phỏng của tác giả).

## 5. Đầu ra

Các thư mục dưới đây được tạo bên trong `code/` khi chạy lệnh.

```
runs/<kịch_bản>/<phương_pháp>/seed<k>/
    config.json   toàn bộ tham số của run
    metrics.csv   mỗi episode: reward, cost, latency, energy, violation, projections, thời gian
    val.csv       chi phí kiểm định mỗi 25 episode
    best.pt       actor tốt nhất trên tập kiểm định (dùng để đánh giá)
results/<nhóm>.csv  kết quả kiểm tra của từng phương pháp, từng seed
figures/
    fig3_training.png    phần thưởng và chi phí theo episode
    fig4_cost.png        chi phí theo D, c, số UAV, số thiết bị
    fig5_trajectory.png  quỹ đạo UAV của MATD3 trong 1 episode
    tables.md            bảng so sánh (có % chênh lệch và Welch t-test), Bảng 3–6
```

Ý nghĩa các cột: `cost` = J(t) trung bình mỗi slot (chỉ số chính, càng thấp càng tốt);
`latency` = độ trễ trung bình (s); `energy` = năng lượng thiết bị (J); `violation` = tỉ lệ
nhiệm vụ trễ hạn; `projections` = số lần phải sửa vị trí UAV mỗi slot.

## 6. Kết quả

Kết quả đầy đủ nằm trong [code/results/](code/results) và [code/figures/](code/figures) (xem [tables.md](code/figures/tables.md)).
Nhóm so sánh chính, quét tham số, 5 UAV, số thiết bị và biến thể kênh chạy **đúng quy mô bài báo**
(1000 episode, 5 seed huấn luyện, đánh giá trên 3 seed kiểm tra × 5 episode).

| Chi phí J (thấp hơn là tốt hơn) | Tải danh định | Tải khó |
|---|---|---|
| **MATD3** | **0.190 ± 0.005** | **1.767 ± 0.081** |
| MADDPG | 0.193 ± 0.003 | 1.814 ± 0.135 |
| MAPPO | 0.210 ± 0.011 | 2.019 ± 0.073 |
| Fixed position | 0.309 ± 0.021 | 2.375 ± 0.074 |
| Greedy centroid | 0.288 ± 0.009 | 2.388 ± 0.039 |
| HAPS-heavy | 0.298 ± 0.006 | 2.310 ± 0.067 |

- MATD3 thấp hơn MAPPO 9.8% và 12.5%, thấp hơn các luật cố định 23.5–38.7% (Welch, p < 0.01).
- MATD3 chỉ thấp hơn MADDPG 2.0% và 2.6%, **không có ý nghĩa thống kê** (p = 0.21 và 0.53), giống nhận xét của bài báo.
- Với 5 UAV, 40 thiết bị, MATD3 vẫn thấp nhất (0.269). Kênh LoS/NLoS và giao thoa chỉ tăng chi phí MATD3 1.8% và 3.9%; thu hẹp băng HAPS còn 3 MHz tăng 16%.
- Bảng 4–5 (cắt bỏ, η_max; 1000 episode, 3 seed): chia đều tài nguyên làm chi phí tăng 32% và 18% (p < 0.01), là thành phần quan trọng nhất; cố định số mũ ở tải khó cho kết quả trùng khớp bản đầy đủ, đúng như chứng minh trong báo cáo.

![Hình 3](code/figures/fig3_training.png)
![Hình 4](code/figures/fig4_cost.png)

Kết quả của bài báo để đối chiếu (chi phí J, tải danh định, M = 3): MATD3 0.183 (tải khó 1.779);
MATD3 thấp hơn MAPPO 15.4–16.9% và thấp hơn MADDPG 2.3–7.5% (khác biệt với MADDPG nằm trong dao động
giữa các lần chạy), tức MADDPG ≈ 0.187 và MAPPO ≈ 0.216 ở tải danh định. Các số 0.188, 0.194, 0.262 trong
Hình 3 của bài báo là trung bình 20 episode huấn luyện cuối, không phải chi phí kiểm tra.

Thư mục [code/ket_qua_mau](code/ket_qua_mau) giữ kết quả của một lần chạy **ngắn** trước đó
(150 episode, 2 seed), chỉ để minh hoạ đầu ra.