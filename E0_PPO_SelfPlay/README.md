# Task 9 — MAPPO Self-Play (ZSC-Eval)

**Trạng thái training:** hoàn thành 9/9 runs, mỗi run 10 triệu environment steps. Run cuối hoàn thành lúc 07:48:47 15/12/2026 (UTC+7), trước deadline 20/12/2026. Formal stochastic evaluation chưa thực hiện trong bộ artifacts này.

## 1. Training configurations và provenance

- Framework/algorithm: ZSC-Eval / MAPPO Self-Play.
- Upstream commit: [`f940869afc42b688332a385892d8dbb57a190f95`](https://github.com/sjtu-marl/ZSC-Eval/tree/f940869afc42b688332a385892d8dbb57a190f95). Expected/observed commit trùng khớp ở cả 9 runs.
- SHA-256 training entrypoint: `918814dc674df4ff1ec8ea77c37665f3856d7b2745e5605ad35ca007ddeafb73`.
- Overcooked `old`; 2 agents; seeds 1, 2, 3; horizon 400; 50 rollout threads; PPO epochs 15; recurrent policy; reward shaping horizon 100 triệu; entropy coefficients 0.2, 0.05, 0.01 tại 0, 5M, 10M steps.
- Training evaluation: `--eval_stochastic --eval_episodes 100 --n_eval_rollout_threads 10`. Log tại 10M steps ghi 10 episodes/lần, không phải formal evaluation 100 episodes/cặp.
- Cấu hình chi tiết gốc: `command.sh`, `run_manifest.json`, `policy_config.pkl` trong từng seed. Đường dẫn tuyệt đối trong command/manifest là đường dẫn máy huấn luyện, cần điều chỉnh khi tái chạy.

## 2. Training artifacts

| Layout | Seed | Steps | Final training evaluation (mean sparse reward, 10 episodes) | Checkpoints lưu | Artifacts |
|---|---:|---:|---:|---:|---|
| Forced Coordination (`random0`) | 1 | 10,000,000 | 220.00 | 1 | [seed1](random0/seed1/) |
| Forced Coordination (`random0`) | 2 | 10,000,000 | 220.00 | 1 | [seed2](random0/seed2/) |
| Forced Coordination (`random0`) | 3 | 10,000,000 | 208.00 | 1 | [seed3](random0/seed3/) |
| Coordination Ring (`random1`) | 1 | 10,000,000 | 320.00 | 52 | [seed1](random1/seed1/) |
| Coordination Ring (`random1`) | 2 | 10,000,000 | 338.00 | 1 | [seed2](random1/seed2/) |
| Coordination Ring (`random1`) | 3 | 10,000,000 | 320.00 | 1 | [seed3](random1/seed3/) |
| Asymmetric Advantages (`unident_s`) | 1 | 10,000,000 | 494.00 | 1 | [seed1](unident_s/seed1/) |
| Asymmetric Advantages (`unident_s`) | 2 | 10,000,000 | 494.00 | 1 | [seed2](unident_s/seed2/) |
| Asymmetric Advantages (`unident_s`) | 3 | 10,000,000 | 500.00 | 1 | [seed3](unident_s/seed3/) |

- [run_summary.csv](run_summary.csv): trạng thái, thời điểm, commit, số checkpoints/logs, checksum và nguồn ZIP gốc.
- [SHA256SUMS](SHA256SUMS): SHA-256 của toàn bộ file training được đóng gói. Kiểm tra từ thư mục này bằng `sha256sum -c SHA256SUMS` (Linux/WSL).
- Mỗi seed gồm `command.sh`, `run_manifest.json`, `policy_config.pkl`, `train_stdout.log`, `logs/` (92 TensorBoard event files) và `models/` (actor checkpoint). Tổng 828 TensorBoard files và 60 actor checkpoints, trong đó đủ 9 checkpoint cuối `actor_periodic_10000000.pt`.
- `random1/seed1` có đủ 52 checkpoints trong ZIP nguồn; 8 runs còn lại chỉ có final checkpoint. Manifest gốc ghi danh sách checkpoints sinh ra trong training, không khẳng định các checkpoints ngoài final đều có trong ZIP nguồn.
- Nội dung các file training được giữ nguyên từng byte; bỏ cây đường dẫn máy huấn luyện phía trước `run1/`, giữ nguyên cấu trúc `logs/`, `models/`. Manifest giữ nguyên đường dẫn gốc để truy xuất provenance. Không đóng gói lại cache Matplotlib của `random1/seed1` vì không phải sản phẩm training. ZIP gốc không được lặp lại trong thư mục này.

## 3. Evaluation theo E0

Tham chiếu [E0 v2](../E0_ZSC_Eval/README.md). Theo manifest Task 9, bước tiếp theo là stochastic cross-play 3 × 3 ordered pairs/layout, ít nhất 100 episodes/cặp (2.700 episodes cho 3 layouts nếu dùng 100). Giữ thứ tự Player 0/Player 1, horizon 400 và lưu sparse reward từng episode; E0 sử dụng evaluation seed 2026. Cần xác minh khả năng load checkpoint và tương thích môi trường `old` trước khi chạy; E0 dùng `new`. Kết quả training evaluation ở bảng trên không thay thế kết quả formal stochastic evaluation.

## 4. Minh chứng đóng góp

Sau khi push thư mục này, ghi lại commit của repo nhóm và link thư mục trong nhật ký đóng góp. Source commit upstream ở mục 1 khác với commit lưu artifacts trên repo nhóm.
