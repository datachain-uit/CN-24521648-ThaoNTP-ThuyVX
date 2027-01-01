# E0 — MAPPO Self-Play trên ZSC-Eval / Overcooked

**Cập nhật:** 26/11/2026 · **Trạng thái:** Đã huấn luyện 3 seeds × 10 triệu steps; hoàn thành đánh giá E0 v2 (1.800 episodes) và hậu xử lý thống kê.

## 1. Tổng quan

Thí nghiệm E0 là baseline **MAPPO Self-Play** trên Overcooked (`overcooked_version=new`, layout `cramped_room`). Mục tiêu là kiểm tra quy trình huấn luyện/tái lập, khả năng Self-Play và hiệu quả **cross-play giữa các checkpoint từ ba seed**. Đây là **agent–agent evaluation**, không phải thí nghiệm với người thật, cũng không chứng minh tổng quát hóa sang unseen human partners.

- **Nguồn gốc:** [sjtu-marl/ZSC-Eval](https://github.com/sjtu-marl/ZSC-Eval), commit `f940869afc42b688332a385892d8dbb57a190f95`.
- **Minh chứng E0 v2:** [commit 5b05b40 (26/11/2026)](https://github.com/datachain-uit/CN-24521648-ThaoNTP-ThuyVX/commit/5b05b4031b9257b45ad32edd649e702d1b507ad1); [notebook E0 v2](notebooks/e0-evaluation-fixed.ipynb); [tóm tắt M0 nửa trang](reports/E0_M0_Summary.md).
- **Training:** MAPPO Self-Play, seeds `1, 2, 3`, mỗi seed `10,000,000` environment steps, horizon `400`, `n_rollout_threads=50`, `ppo_epoch=15`.
- **Hệ thống:** Kaggle, Python 3.9.23 (micromamba), PyTorch 2.5.1, CUDA 11.8. Kaggle phát hiện 2 × Tesla T4; **không khẳng định cả hai GPU đã được sử dụng**.
- **Evaluation v2:** 9 *ordered pairs* (Player 0 × Player 1) × 2 chế độ (deterministic/stochastic) × 100 episodes = **1.800 episodes**; eval seed `2026`, 2 evaluation rollout threads, 400 steps/episode. Kết quả này **thay thế protocol 50 episodes cho mục đích báo cáo chính**, nhưng dữ liệu v1 vẫn giữ để truy xuất lịch sử.

## 2. Kết quả chính

Bảng dưới là **mean episodic sparse reward**; thứ tự cặp luôn là `Player 0 × Player 1`.

| Player 0 × Player 1 | Deterministic | Stochastic | Δ (Stoch − Det) |
|---|---:|---:|---:|
| Seed 1 × Seed 1 | 240.00 | 239.60 | -0.40 |
| Seed 1 × Seed 2 | 240.00 | 239.40 | -0.60 |
| Seed 1 × Seed 3 | 210.00 | 214.60 | +4.60 |
| Seed 2 × Seed 1 | 240.00 | 238.90 | -1.10 |
| Seed 2 × Seed 2 | 240.00 | 235.70 | -4.30 |
| Seed 2 × Seed 3 | 240.00 | 237.90 | -2.10 |
| Seed 3 × Seed 1 | 210.00 | 215.50 | +5.50 |
| Seed 3 × Seed 2 | 20.00 | 232.30 | +212.30 |
| Seed 3 × Seed 3 | 240.00 | 239.80 | -0.20 |

- **Stochastic là chế độ đánh giá chuẩn từ M1** theo Review 07 (04/12/2026): SP × SP đạt lần lượt **239,6 / 235,7 / 239,8**; cross-play khác seed dao động **214,6–239,4**.
- **Seed 3 (Player 0) × Seed 2 (Player 1):** deterministic **20,0**, stochastic **232,3**; hiệu số **+212,3** với bootstrap CI 95% **[209,7; 214,8]**. Kết quả **phù hợp với hiện tượng kẹt ở lựa chọn argmax**, không nên diễn giải ô 20 thành xung đột quy ước bền vững; chưa có trajectory cấp timestep để kết luận nguyên nhân một cách trực tiếp.
- **Bất đối xứng giảm rõ rệt trong stochastic:** Seed 2 × Seed 3 đạt **237,9**, chiều ngược lại đạt **232,3**, trong khi deterministic lần lượt **240** và **20**. Chênh lệch cross-play còn nhất quán ở cặp Seed 1 ↔ Seed 3 (**214,6** và **215,5**), là trường hợp đáng lưu ý để nghiên cứu thêm về khác biệt quy ước.
- Deterministic cho `std=0` ở cả 9 cặp do giao thức với hành động argmax và trạng thái đầu cố định; không chứng minh độ bền vững trước partner/trạng thái mới.

**Thống kê đầy đủ (18 nhóm):** `results/evaluation/v2/evaluation_summary_100.csv` gồm mean, sample std (`ddof=1`), percentile bootstrap CI 95% (10.000 resamples) và số giá trị reward phân biệt; bảng chênh lệch + CI ở `deterministic_vs_stochastic.csv`. Reward từng episode được lưu trong `episode_rewards.csv` (**1.800 dòng**).

### Biểu đồ

- [Sparse learning curve — 3 seeds, mean ± sample std](results/evaluation/v2/learning_curve_sparse_mean_std.png)
- [Shaped learning curve — 3 seeds, mean ± sample std](results/evaluation/v2/learning_curve_shaped_mean_std.png)
- [Deterministic cross-play heatmap](results/evaluation/v2/crossplay_heatmap_deterministic_100.png)
- [Stochastic cross-play heatmap](results/evaluation/v2/crossplay_heatmap_stochastic_100.png)

**Chú thích learning curves (sparse và shaped):** Tung độ là **reward ghi nhận trong các training rollouts** từ TensorBoard, **không phải reward của Evaluation v2**. Mỗi đường thể hiện trung bình trên **3 training seeds**, vùng tô là **mean ± sample std giữa 3 seed**, với 51 điểm/seed/metric được căn chỉnh bằng nội suy tuyến tính trong miền steps giao nhau (20.000–10.000.000 steps). Vùng mean + std có thể vượt **240** quanh 9 triệu steps vì đó là dải thống kê giữa các seed, **không có nghĩa một episode evaluation đã vượt giới hạn 240**. Dữ liệu vẽ: `learning_curve_mean_std.csv`; provenance: `learning_curve_sources.json`.

## 3. Random × Random (baseline v1)

- **50 episodes × 400 steps**, mỗi agent lấy mẫu đều trên 6 primitive actions, seed `2026`.
- **Mean = −0.80; sample std = 2.7405; min = −10; max = 0.** Dữ liệu episode: các episodes **1, 5, 21, 36** có reward `−10`; 46 episodes còn lại nhận `0`.
- Source `overcooked_new/.../overcooked_mdp.py`, hàm `get_recipe_value()`, trả `−10` khi soup được giao không thuộc `state.all_orders`; layout `cramped_room` chỉ định order hợp lệ là soup **3 hành**. Dữ liệu âm phù hợp với cơ chế phạt này; CSV chỉ ghi tổng reward theo episode, **không xác nhận timestep/hành động cụ thể**.
- Random baseline được chạy **trực tiếp trên MDP**, trong khi policy MAPPO dùng **ZSC-Eval runner**. Chưa chứng minh mọi tham số/điều kiện giống hệt, nên coi đây là **baseline tham khảo**, không phải đối chứng hoàn toàn kiểm soát.
- File cần giữ trong repo: `results/evaluation/random_baseline.csv` và `results/evaluation/random_episodes.csv`.

## 4. Cấu trúc artifacts

```text
E0_Environment_Setup_and_Baseline_Evaluation/ZSC_Eval/
├── README.md
├── notebooks/
│   └── e0-evaluation-fixed.ipynb    # notebook E0 v2 đã chạy, 1.800 episodes
├── configs/                         # environment.yml, freeze, hệ thống
├── checkpoints/
│   ├── seed1/                       # actor_periodic_10000000.pt, policy_config.pkl
│   ├── seed2/
│   └── seed3/
├── results/
│   ├── seed1/, seed2/, seed3/       # TensorBoard logs và training artifacts
│   └── evaluation/
│       ├── random_baseline.csv
│       ├── random_episodes.csv
│       ├── crossplay_3x3.csv        # lịch sử v1: 50 episodes/cặp
│       └── v2/
│           ├── episode_rewards.csv
│           ├── evaluation_summary.csv          # thống kê gốc trên Kaggle
│           ├── evaluation_summary_100.csv      # CI 95%, unique rewards
│           ├── deterministic_vs_stochastic.csv
│           ├── crossplay_heatmap_deterministic_100.png
│           ├── crossplay_heatmap_stochastic_100.png
│           ├── learning_curve_sparse_mean_std.png
│           ├── learning_curve_shaped_mean_std.png
│           ├── learning_curve_mean_std.csv
│           ├── learning_curve_sources.json
│           ├── checkpoint_sha256.json
│           ├── checkpoint_sha256.csv
│           ├── eval_source_modifications.md
│           └── evaluation_protocol_v2.json
├── scripts/
│   ├── eval_crossplay_v2.py         # bản patched eval.py thực tế đã chạy trên Kaggle
│   ├── complete_e0_v2.py           # xử lý thống kê, hash, docs
│   ├── plot_learning_curves_v2.py
│   └── verify_negative_reward.py   # optional: replay chi tiết theo timestep
└── reports/
    └── E0_Report.md
```

*Các file JSON/log và checkpoint được lưu theo layout và seed trong các thư mục tương ứng.*

## 5. Khả năng tái lập và thay đổi so với ZSC-Eval gốc

1. Clone [upstream](https://github.com/sjtu-marl/ZSC-Eval) tại commit `f940869afc42b688332a385892d8dbb57a190f95`, cài môi trường tương thích với `configs/` và notebooks đã chạy.
2. **Thay đổi trong đánh giá, không huấn luyện lại:** bản `scripts/eval_crossplay_v2.py` giữ cố định mapping `agent0 → Player 0`, `agent1 → Player 1` cả hai nửa rollout threads, gồm thứ tự featurization; lưu reward của **từng episode** thành `*_episodes.json`. Chế độ stochastic bật bằng flag upstream `--eval_stochastic`; `--use_wandb` được dùng để tắt W&B theo parser của repo gốc.
3. **Không chỉnh sửa** checkpoints, mô hình MAPPO, quy tắc transition/reward của Overcooked. Xem `results/evaluation/v2/eval_source_modifications.md` (mô tả + SHA-256 của script), và `results/evaluation/v2/evaluation_protocol_v2.json` (giao thức chạy).
4. Hậu xử lý: `scripts/complete_e0_v2.py` đọc ZIP `E0_Evaluation_V2_Complete.zip` từ Kaggle, tạo 18 hàng thống kê, 9 so sánh, 2 heatmaps, SHA-256; `scripts/plot_learning_curves_v2.py` đọc TensorBoard để tạo 2 curves mean ± std. **Không cần chạy lại 1.800 episodes.**
5. Mã định danh/checksum checkpoint: `results/evaluation/v2/checkpoint_sha256.json` và `checkpoint_sha256.csv`; báo cáo chi tiết trong [E0_Report.md](reports/E0_Report.md).

**Lưu ý khi tái chạy hậu xử lý:** `complete_e0_v2.py` tự tạo/chỉnh một khối đánh dấu `E0_V2_REPORT_START/END`; với bản tài liệu đã biên tập này (không có khối đánh dấu), chạy lại sẽ chèn thêm nội dung tự động và gây trùng lặp. **Không chạy lại script trên hai file này nếu không sao lưu và chủ động xử lý phần trùng.**

## 6. Giới hạn và lưu ý khi chia sẻ

- Ba seed huấn luyện không tương đương với 100 partners độc lập; 100 episodes cùng checkpoint/eval seed không xác nhận generalization sang unseen humans.
- CI bootstrap chỉ mô tả biến thiên reward của **protocol hiện tại**, không phải khoảng tin cậy cho chất lượng phối hợp với mọi đối tác.
- Pilot 1M đã được báo cáo runtime **18,53 phút**, nhưng log gốc không còn đầy đủ; không xem là bằng chứng đo lại.
- Không commit token, `kaggle.json` hay dữ liệu nhạy cảm; dùng Git LFS hoặc kho artifact ngoài Git nếu checkpoint quá lớn.

## 7. Tài liệu

- [Báo cáo E0 chi tiết](reports/E0_Report.md)
- [ZSC-Eval (upstream)](https://github.com/sjtu-marl/ZSC-Eval)
- [ZSC-Eval paper](https://arxiv.org/abs/2310.05208)
