# E0 — ZSC-Eval: MAPPO Self-Play trên Overcooked

## 1. Mục tiêu

Tái lập thí nghiệm **Self-Play (SP)** với **MAPPO** trên môi trường **Overcooked – `cramped_room`** bằng mã nguồn ZSC-Eval. Thí nghiệm E0 gồm:

1. Thiết lập môi trường và chạy thử **1 triệu environment steps** để ước lượng runtime.
2. Huấn luyện **3 seed độc lập (1, 2, 3)**, mỗi seed **10 triệu environment steps**.
3. Lưu checkpoint, cấu hình, log và dữ liệu TensorBoard để kiểm tra và tái lập kết quả.
4. Đánh giá SP × SP, cross-play 3 × 3 và random baseline; tổng hợp learning curve và runtime.

> **Trạng thái tài liệu (13/11/2026):** Pilot đã chạy nhưng mất output gốc; Seed 1 đã hoàn thành 10M steps. Kết quả Seed 2, Seed 3 và phần đánh giá sẽ được bổ sung sau khi thực hiện. Các tên file đầu ra của phần đánh giá dưới đây là cấu trúc *dự kiến*, không phải kết quả đã có.

## 2. Mã nguồn và môi trường

- **Repository gốc:** [sjtu-marl/ZSC-Eval](https://github.com/sjtu-marl/ZSC-Eval)
- **Git commit đã sử dụng:** `f940869afc42b688332a385892d8dbb57a190f95`
- **Environment:** Overcooked, layout `cramped_room` (bản `new` của ZSC-Eval)
- **Thuật toán:** MAPPO, Self-Play
- **Nền tảng thực thi:** Kaggle Notebook
- **Python:** 3.9.23 (micromamba)
- **PyTorch:** 2.5.1; CUDA 11.8
- **GPU được phát hiện:** 2 × NVIDIA Tesla T4 (không hàm ý cả hai GPU cùng được sử dụng khi huấn luyện)

Chi tiết các package và môi trường thực tế nằm ở `configs/` (lấy từ output `E0_setup/` của Kaggle Seed 1).

### Cấu hình huấn luyện chính

| Tham số | Giá trị |
|---|---|
| Layout | `cramped_room` |
| Algorithm | MAPPO Self-Play |
| Steps/seed (full) | 10,000,000 |
| Seed (full) | 1, 2, 3 |
| `n_rollout_threads` | 50 |
| `episode_length` | 400 |
| `ppo_epoch` | 15 |
| `save_interval` | 25 |
| `eval_interval` | 20 |
| `n_eval_rollout_threads` | 10 |
| Entropy coefficients | `[0.2, 0.05, 0.01]` |
| Entropy schedule horizons | `[0, 5000000, 10000000]` |

Các giá trị trên được ghi nhận từ quá trình thiết lập thí nghiệm; để chạy lại chính xác, ưu tiên **script đã thực thi** trong `scripts/` và thông tin cấu hình lưu kèm checkpoint.

## 3. Cấu trúc thư mục

```text
E0_ZSC_Eval/
├── README.md
├── notebooks/
│   ├── E0_Setup.ipynb
│   ├── E0_Pilot_1M.ipynb
│   ├── E0_SP_Seed1_10M.ipynb
│   ├── E0_SP_Seed2_10M.ipynb           # bổ sung khi có
│   ├── E0_SP_Seed3_10M.ipynb           # bổ sung khi có
│   └── E0_Evaluation.ipynb            # bổ sung khi có
├── configs/
│   ├── environment.yml
│   ├── requirements.txt
│   ├── pip_freeze.txt
│   ├── conda_explicit.txt
│   ├── system_info.json
│   ├── nvidia_smi.txt
│   └── README_setup.md                # nếu có trong E0_setup
├── scripts/
│   ├── train_sp_pilot.sh              # nếu trích xuất được từ notebook Pilot
│   ├── train_sp_seed1.sh              # bản sao train_sp_full.sh của Seed 1
│   ├── train_sp_seed2.sh              # bổ sung khi có
│   ├── train_sp_seed3.sh              # bổ sung khi có
│   └── train_warmup.sh
├── results/
│   ├── pilot/                         # chưa có output gốc
│   ├── seed1/
│   │   ├── train_10m.log
│   │   ├── training_metrics.json
│   │   └── tensorboard_logs/
│   ├── seed2/                         # bổ sung khi có
│   ├── seed3/                         # bổ sung khi có
│   └── evaluation/                    # bổ sung khi có
├── checkpoints/
│   ├── seed1/
│   │   ├── actor_periodic_10000000.pt
│   │   └── policy_config.pkl
│   ├── seed2/                         # bổ sung khi có
│   └── seed3/                         # bổ sung khi có
└── reports/
    └── E0_Report.md                   # bổ sung khi viết báo cáo
```

> Cấu trúc trên là **đích tổ chức**. Không tạo file kết quả rỗng để giả làm artifact; chỉ đưa file vào khi thực sự có. Các thư mục TensorBoard có thể chứa nhiều thư mục con và file `events.out.tfevents.*`.

## 4. Tiến độ và kết quả

| Giai đoạn | Seed | Target steps | Completed steps | Runtime | Trạng thái |
|---|---:|---:|---:|---:|---|
| Pilot | 1 | 1,000,000 | 1,000,000 (đã ghi nhận) | 18.53 phút | Đã chạy; mất log/checkpoint gốc |
| Full SP | 1 | 10,000,000 | 10,000,000 | 11,328.74 giây ≈ 3.147 giờ | **Hoàn thành** (`exit_code=0`) |
| Full SP | 2 | 10,000,000 | — | — | Chưa cập nhật |
| Full SP | 3 | 10,000,000 | — | — | Chưa cập nhật |
| Evaluation | — | — | — | — | Chưa cập nhật |

### Pilot 1M

- Notebook: `notebooks/E0_Pilot_1M.ipynb`.
- Thời gian chạy đã ghi nhận: **18.53 phút**; RAM peak ước lượng trước đó: **10.631 GB**.
- **Giới hạn lưu trữ:** Output gốc của phiên Kaggle Pilot (logs/checkpoint/metrics) không được bảo toàn sau khi session kết thúc. Hiện còn notebook và các số liệu ghi lại; **không coi các số liệu này là đã được kiểm chứng bằng artifact gốc**.
- Nếu cần nộp đầy đủ bằng chứng Pilot, phải khôi phục artifact từ một phiên Kaggle còn lưu hoặc chạy lại Pilot.

### Full Self-Play — Seed 1

- Experiment: `sp_e0_seed1`.
- Layout: `cramped_room`.
- `target_steps=10000000`, `completed_steps=10000000`.
- `runtime_seconds=11328.74`, tương đương khoảng **3.147 giờ**.
- `exit_code=0`, `success=true`.
- Checkpoint đã ghi nhận: `actor_periodic_10000000.pt`.
- Output Kaggle: `E0_seed1/` và `E0_setup/`.
- **Kiểm tra sau tải:** xác nhận `training_metrics.json`, `train_10m.log`, script, checkpoint, `policy_config.pkl` và các event files cần dùng đã được sao lưu đầy đủ trước khi đánh dấu artifact là hoàn chỉnh.

## 5. Tái lập thí nghiệm

1. Clone ZSC-Eval tại commit nêu ở mục 2.
2. Xem `configs/environment.yml`, `configs/requirements.txt` và `configs/pip_freeze.txt` để khôi phục môi trường tương thích. Các file này là **bản ghi môi trường**, không bảo đảm cài nguyên trạng được trên mọi máy.
3. Mở notebook tương ứng trong `notebooks/` và kiểm tra đường dẫn Kaggle, phụ thuộc cùng các cell chuẩn bị dữ liệu/cache.
4. Đối chiếu script trong `scripts/` với phiên bản chạy thực tế; điều chỉnh seed và đường dẫn đầu ra cho từng lần chạy độc lập.
5. Kiểm tra `training_metrics.json`, `train_10m.log`, checkpoint và TensorBoard event files để xác nhận kết quả huấn luyện.

**Lưu ý:** Đã từng gặp cache planner `*.pkl` không hoàn chỉnh khi khởi tạo nhiều worker. Quá trình smoke test thành công sau khi dọn cache lỗi và khởi tạo lại planner trước khi huấn luyện. Không tái sử dụng các file cache planner bị hỏng.

## 6. Kế hoạch đánh giá E0

Sau khi có checkpoint của đủ ba seed:

- **Learning curve:** trích xuất reward theo environment steps từ TensorBoard event files; so sánh giữa các seed.
- **SP × SP:** đánh giá mỗi seed phối hợp với chính sách cùng seed (đường chéo của ma trận).
- **Cross-play 3 × 3:** đánh giá tất cả các cặp seed theo quy tắc phân vai/ghép chính sách được xác định trong script đánh giá.
- **Random baseline:** random × random để làm mốc so sánh.
- **Số episode:** tối thiểu 50 episode cho mỗi cấu hình đánh giá theo kế hoạch.
- **Báo cáo:** bảng reward/success metrics theo công thức được triển khai thực tế, cùng runtime và cấu hình đánh giá.

**Chưa có kết quả evaluation tại thời điểm lập README này.** Không suy ra chất lượng phối hợp chỉ từ việc training hoàn thành.

## 7. Lưu trữ artifact và GitHub

- Giữ checkpoint, `policy_config.pkl`, scripts, logs và cấu hình cùng seed tương ứng.
- Giữ **bản lưu đầy đủ TensorBoard logs** trong kho artifact (máy cá nhân/Kaggle hoặc vị trí lưu trữ khác); trên GitHub có thể chỉ đưa các metric đã trích xuất nếu kích thước/ số lượng file quá lớn.
- Với file checkpoint lớn, cân nhắc Git LFS hoặc lưu ngoài Git và ghi đường dẫn cùng checksum trong README.
- **Không commit** Kaggle API token, `kaggle.json`, access token, thông tin đăng nhập hoặc dữ liệu nhạy cảm.
- Có thể kiểm tra tính toàn vẹn bằng SHA-256 trước và sau khi chuyển file.

## 8. Nguồn tham khảo

- Source code: https://github.com/sjtu-marl/ZSC-Eval
- Paper: *ZSC-Eval: An Evaluation Toolkit and Benchmark for Multi-agent Zero-shot Coordination* — https://arxiv.org/abs/2310.05208

---

**Ghi chú:** README phản ánh số liệu và trạng thái artifact đã được ghi nhận đến ngày **13/11/2026**. Cập nhật tiến độ, seed, đường dẫn checkpoint và file đánh giá khi có kết quả mới.
