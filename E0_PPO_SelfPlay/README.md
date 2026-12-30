# E0_PPO_SelfPlay — Task 9 phục vụ M1: huấn luyện MAPPO Self-Play và đánh giá self-play, cross-play

Nhóm đã hoàn thành **9/9 lượt huấn luyện** trên ZSC-Eval và **2.700 episode đánh giá chính thức** (formal stochastic evaluation) trên 3 layout Overcooked.

## 1. Kết quả đánh giá chính thức

Mỗi layout có 3 policy được huấn luyện với các seed 1, 2 và 3. Nhóm đánh giá tất cả 9 cặp có thứ tự (Player 0, Player 1), mỗi cặp 100 episode. Cặp (1, 2) và (2, 1) được tính riêng.

- **Self-play (SP)** ghép cùng seed ở hai vị trí, gồm 3 cặp và 300 episode mỗi layout.
- **Cross-play (XP)** ghép hai seed khác nhau, gồm 6 cặp và 600 episode mỗi layout.

Bảng dưới ghi **sparse reward trung bình mỗi episode**, làm tròn đến hai chữ số thập phân.

| Layout | Mã layout | Self-play | Cross-play |
|---|---|---:|---:|
| Forced Coordination | `random0` | 218.00 | 201.83 |
| Coordination Ring | `random1` | 325.67 | 205.17 |
| Asymmetric Advantages | `unident_s` | 495.13 | 456.83 |

Nguồn số liệu theo từng cặp seed nằm trong [evaluation_summary.csv](./evaluation/stochastic_100/evaluation_summary.csv). Điểm mỗi nhóm được tính bằng trung bình các giá trị `mean` theo `layout` và `pair_type`, vì mỗi cặp có cùng số episode.

Xem thêm [điểm từng episode](./evaluation/stochastic_100/episode_rewards.csv) và [cấu hình đánh giá](./evaluation/stochastic_100/evaluation_protocol.json).

## 2. Cấu hình huấn luyện

- Framework và thuật toán dùng cho cả 9 lượt là ZSC-Eval và MAPPO Self-Play. Cả 9 lượt đều khớp với [commit upstream f940869](https://github.com/sjtu-marl/ZSC-Eval/tree/f940869afc42b688332a385892d8dbb57a190f95).
- SHA-256 của training entrypoint là `918814dc674df4ff1ec8ea77c37665f3856d7b2745e5605ad35ca007ddeafb73`.
- Môi trường Overcooked `old` có 2 agent, horizon 400. Tham khảo [E0 v2](../E0_ZSC_Eval/README.md) cho môi trường `new`.
- Mỗi lượt chạy 10 triệu environment steps với recurrent policy, 50 rollout threads, 15 PPO epochs và reward shaping horizon 100 triệu bước. Hệ số entropy lần lượt là 0.2, 0.05 và 0.01 tại các mốc 0, 5 triệu và 10 triệu bước.
- Lệnh đánh giá trong training dùng `--eval_stochastic --eval_episodes 100 --n_eval_rollout_threads 10`. Log tại mốc 10 triệu bước ghi nhận 10 episode mỗi lần đánh giá.

## 3. Kết quả trong quá trình huấn luyện

Lượt cuối hoàn thành lúc 07:48:47 ngày 15/12/2026 (UTC+7), trước hạn 20/12/2026. Điểm dưới đây là sparse reward trung bình của **10 episode trong log huấn luyện** tại mốc 10 triệu bước. Các episode này được tính riêng với 2.700 episode ở mục 1.

| Layout | Seed | Điểm trong log | Số checkpoint lưu | Thư mục |
|---|---:|---:|---:|---|
| random0 | 1 | 220.00 | 1 | [seed1](./random0/seed1/) |
| random0 | 2 | 220.00 | 1 | [seed2](./random0/seed2/) |
| random0 | 3 | 208.00 | 1 | [seed3](./random0/seed3/) |
| random1 | 1 | 320.00 | 52 | [seed1](./random1/seed1/) |
| random1 | 2 | 338.00 | 1 | [seed2](./random1/seed2/) |
| random1 | 3 | 320.00 | 1 | [seed3](./random1/seed3/) |
| unident_s | 1 | 494.00 | 1 | [seed1](./unident_s/seed1/) |
| unident_s | 2 | 494.00 | 1 | [seed2](./unident_s/seed2/) |
| unident_s | 3 | 500.00 | 1 | [seed3](./unident_s/seed3/) |

## 4. Tệp huấn luyện và nguồn dữ liệu

- [run_summary.csv](./run_summary.csv) tổng hợp trạng thái, thời điểm, commit, số checkpoint, log, checksum và nguồn ZIP của từng lượt.
- [SHA256SUMS](./SHA256SUMS) lưu checksum của các tệp huấn luyện. Chạy `sha256sum -c SHA256SUMS` từ thư mục này trên Linux hoặc WSL để kiểm tra.
- Mỗi thư mục seed chứa `command.sh`, `run_manifest.json`, `policy_config.pkl`, `train_stdout.log`, `logs/` và `models/`. Khi chạy lại, điều chỉnh đường dẫn tuyệt đối trong lệnh và manifest theo máy hiện tại.
- Mỗi lượt có 92 tệp sự kiện TensorBoard, tổng cộng 828 tệp. Trong 60 actor checkpoint có đủ 9 checkpoint cuối `actor_periodic_10000000.pt`.
- ZIP nguồn của `random1/seed1` chứa 52 checkpoint. Tám lượt còn lại chỉ lưu checkpoint cuối. Manifest liệt kê các checkpoint đã sinh trong quá trình huấn luyện nên số lượng có thể khác với số tệp trong ZIP.
- Các tệp huấn luyện giữ nguyên nội dung và cấu trúc `logs/`, `models/`. Khi đóng gói, nhóm bỏ phần đường dẫn trước `run1/`, giữ đường dẫn gốc trong manifest và loại cache Matplotlib của `random1/seed1`. Thư mục này không chứa bản sao ZIP gốc.

## 5. Minh chứng đóng góp

[Commit 3d736d0](https://github.com/datachain-uit/CN-24521648-ThaoNTP-ThuyVX/commit/3d736d02d3b420b82722633b5f893b9624e4f2d5) lưu kết quả đánh giá stochastic của Task 9 trên repo nhóm. Commit upstream ở mục 2 xác định phiên bản mã nguồn dùng để huấn luyện.

