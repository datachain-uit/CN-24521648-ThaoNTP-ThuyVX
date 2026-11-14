# Báo cáo thực nghiệm E0 — Self-Play MAPPO trên ZSC-Eval

**Môi trường:** Overcooked (`overcooked_version=new`) — `cramped_room`  
**Thuật toán:** MAPPO, huấn luyện Self-Play (SP)  
**Quy mô:** 3 seeds độc lập × 10.000.000 environment steps/seed  
**Ngày tổng hợp:** 14/11/2026

## 1. Mục tiêu và phạm vi

Thực hiện baseline E0 bằng ZSC-Eval: (i) kiểm tra khả năng chạy và ước lượng runtime với pilot 1 triệu steps; (ii) huấn luyện Self-Play MAPPO với 3 seeds độc lập, mỗi seed 10 triệu steps; (iii) vẽ learning curve; (iv) đánh giá SP × SP, cross-play 3 × 3 và Random × Random; (v) lưu runtime, cấu hình và kết quả để phục vụ tái lập.

Đây là thí nghiệm **hợp tác giữa các AI agents**, không sử dụng dữ liệu Human–Human và không bao gồm đánh giá trực tiếp với người tham gia.

## 2. Thiết lập thực nghiệm

| Thành phần | Thiết lập |
|---|---|
| Framework | ZSC-Eval |
| Environment | Overcooked (phiên bản `new`) |
| Layout | `cramped_room` |
| Algorithm | MAPPO Self-Play |
| Training | 3 independent seeds, 10.000.000 environment steps/seed |
| Evaluation horizon | 400 steps/episode |
| SP × SP | 50 episodes/cặp |
| Cross-play | 9 cặp có thứ tự, 50 episodes/cặp; cố định vai trò Player 0/Player 1 |
| Random × Random | 50 episodes, mỗi agent lấy mẫu đều trên 6 primitive actions |
| Cross-play action selection | Deterministic (theo cấu hình evaluation đã chạy) |

Môi trường huấn luyện được thiết lập trên Kaggle với Python 3.9.23, PyTorch 2.5.1 và CUDA 11.8. Máy ghi nhận **4 logical CPUs** và **2 NVIDIA Tesla T4 khả dụng**; thông tin này không đồng nghĩa hai GPU đều đã được sử dụng cho mỗi lượt huấn luyện. Khâu evaluation được chạy bằng môi trường Python 3.9 có PyTorch CPU.

## 3. Kết quả huấn luyện và runtime

### 3.1. Pilot 1 triệu steps

Theo ghi chép trong quá trình thực nghiệm, pilot 1 triệu steps có runtime khoảng **18,53 phút**. Log pilot gốc không còn đầy đủ nên đây là số liệu ghi nhận trước đó, không phải kết quả đo lại trong phiên đánh giá hiện tại.

### 3.2. Huấn luyện chính thức

| Run | Environment steps | Runtime (seconds) | Runtime (hours) |
|---|---:|---:|---:|
| Seed 1 | 10.000.000 | 11.328,74 | 3,147 |
| Seed 2 | 10.000.000 | 12.395,34 | 3,443 |
| Seed 3 | 10.000.000 | 11.268,54 | 3,130 |
| **Tổng** | **30.000.000** | **34.992,62** | **9,720** |

Runtime trung bình một seed khoảng **3,240 giờ**. Tổng 9,720 giờ là **tổng thời lượng các run**, không mặc nhiên là elapsed wall-clock time nếu các run được chạy song song.

### 3.3. Learning curve

![Learning curve của ba seeds](../results/evaluation/learning_curve.png)

Đồ thị `learning_curve.png` và dữ liệu `learning_curve.csv` ghi lại tiến trình học theo environment steps. Trong kết quả quan sát được, cả ba đường học tiến lên vùng sparse reward xấp xỉ **240** vào khoảng **3,5 triệu steps**. Để kiểm tra chính xác từng điểm và các khoảng dao động, sử dụng dữ liệu CSV gốc thay vì suy ra từ ảnh.

## 4. Kết quả đánh giá

**Độ đo chính:** episodic sparse reward. Các giá trị bên dưới là **mean ± sample standard deviation** tính trên 50 episodes/cặp.

### 4.1. Self-Play (SP × SP)

| Cặp | Mean reward | Std reward | Episodes |
|---|---:|---:|---:|
| Seed 1 × Seed 1 | 240,00 | 0,00 | 50 |
| Seed 2 × Seed 2 | 240,00 | 0,00 | 50 |
| Seed 3 × Seed 3 | 240,00 | 0,00 | 50 |

Tất cả các cặp tự phối hợp của ba seeds đạt sparse reward 240 trong protocol deterministic đã chạy.

### 4.2. Cross-play 3 × 3

Hàng là policy của **Player 0**, cột là policy của **Player 1**; thứ tự hai chính sách được giữ cố định trong từng phép đánh giá.

| Player 0 \ Player 1 | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| **Seed 1** | 240 ± 0 | 240 ± 0 | 210 ± 0 |
| **Seed 2** | 240 ± 0 | 240 ± 0 | 240 ± 0 |
| **Seed 3** | 210 ± 0 | **20 ± 0** | 240 ± 0 |

**Quan sát:**

- Các cặp Self-Play trên đường chéo đều đạt 240.
- Một số cặp Cross-play thấp hơn Self-Play, đặc biệt **Seed 3 (Player 0) × Seed 2 (Player 1) = 20**, trong khi thứ tự ngược lại đạt 240.
- Cross-play trung bình trên toàn bộ 9 cặp có thứ tự là **208,89**; nếu chỉ xét 6 cặp khác seed là **193,33**.
- Mỗi cặp có 50 reward được ghi lại và chỉ có **1 giá trị reward duy nhất** (`unique_rewards = 1`), nên sample standard deviation bằng 0. Kết quả này phù hợp với evaluation deterministic từ cùng trạng thái xuất phát, **không chứng minh** độ bền vững trước môi trường hoặc hành động stochastic.

Tính bất đối xứng giữa hai thứ tự agent là kết quả đáng chú ý và cần được xem xét thêm khi phân tích khả năng phối hợp với unseen partners.

### 4.3. Random × Random

| Baseline | Episodes | Mean reward | Std reward | Min | Max |
|---|---:|---:|---:|---:|---:|
| Random × Random | 50 | **-0,80** | **2,74** | -10,00 | 0,00 |

Hai agent chọn độc lập, đồng xác suất trong 6 primitive actions. Mô phỏng sử dụng trực tiếp `OvercookedGridworld` thuộc `overcooked_new`, horizon tối đa 400 steps, random seed 2026. Reward âm có thể xuất hiện khi môi trường áp dụng penalty; không nên mặc định sparse reward luôn không âm.

**Lưu ý về so sánh:** Random × Random được đánh giá bằng script gọi trực tiếp MDP, còn MAPPO được đánh giá qua runner ZSC-Eval. Cần xác nhận các thiết lập order list, reward configuration, trạng thái ban đầu và điều kiện kết thúc tương đương trước khi diễn giải khoảng cách reward như một so sánh hoàn toàn kiểm soát được mọi biến.

## 5. Tài nguyên và giới hạn đo lường

Các file `resource_usage.csv` và `resource_usage.html` là tài liệu bổ trợ về cấu hình/giám sát tài nguyên đã tổng hợp. Báo cáo này **không đưa ra số đo CPU/RAM/GPU peak mới** khi chưa đối chiếu trực tiếp với các file nguồn. Thông tin GPU khả dụng không được trình bày thành GPU utilization thực tế. Nếu cần peak RSS/GPU memory chính xác cho từng run, phải đo bằng monitoring tương ứng.

## 6. Nhận xét và kết luận

Baseline E0 đã hoàn thành huấn luyện Self-Play cho **3 seeds × 10 triệu steps** và thu được learning curve, Self-Play, Cross-play 3 × 3 cùng Random × Random. Các Self-Play pairs đạt reward 240; tuy nhiên hiệu suất Cross-play không đồng đều, đặc biệt bất đối xứng giữa cặp Seed 2 và Seed 3 khi hoán đổi vị trí player. Đây là dấu hiệu cho thấy hiệu quả phối hợp với partner khác có thể phụ thuộc vào policy pairing và player role.

Các hạn chế chính: evaluation deterministic từ trạng thái khởi tạo cố định khiến độ lệch chuẩn trong từng cặp bằng 0; đánh giá Random × Random được triển khai qua MDP trực tiếp; không có human evaluation; và một số chỉ số tài nguyên chưa được xác minh từ monitoring đầy đủ. Vì vậy chưa thể kết luận về khả năng tổng quát hóa sang người chơi hoặc tính ổn định trước các nhiễu ngẫu nhiên.

**Hướng mở rộng:** đánh giá stochastic và/hoặc nhiều trạng thái ban đầu khác nhau; kiểm tra reward theo từng player role; chuẩn hóa Random × Random với cùng một runner/config; lưu dữ liệu monitoring theo thời gian.

## 7. Tệp kết quả và khả năng tái lập

Cấu trúc đề xuất trong repository:

```text
E0_ZSC_Eval/
├── reports/
│   └── E0_Report.md
└── results/
    └── evaluation/
        ├── learning_curve.png
        ├── sp_selfplay.csv
        ├── crossplay_3x3.csv
        ├── random_baseline.csv
        └── runtime_summary.csv
```

Các tệp bổ trợ nên lưu giữ (nếu có): `learning_curve.csv`, `crossplay_episodes.csv`, `random_episodes.csv`, `resource_usage.csv`, `resource_usage.html`, `eval_crossplay.py`, `eval_random_random.py` và log/config/checkpoints. Riêng bản Cross-play đã chỉnh sửa script evaluation để cố định Player 0/Player 1 và lưu reward từng episode; cần giữ script này để tái lập đúng protocol.

**Nguồn kết quả:** các log huấn luyện và bảng kết quả E0 do nhóm thực nghiệm tạo ra; thời gian ba seeds lấy từ `runtime_summary.csv`; các điểm evaluation lấy từ `sp_selfplay.csv`, `crossplay_3x3.csv` và `random_baseline.csv`.
