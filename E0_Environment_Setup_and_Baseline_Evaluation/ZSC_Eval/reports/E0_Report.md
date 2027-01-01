# Báo cáo E0 — MAPPO Self-Play và Cross-play trên Overcooked (ZSC-Eval)

**Ngày cập nhật:** 07/12/2026 · **Đối chiếu:** Review 07 (04/12/2026)  
**Môi trường:** Overcooked (`overcooked_version=new`, `cramped_room`)  
**Thuật toán:** MAPPO Self-Play  
**Quy mô:** 3 independent seeds × 10.000.000 environment steps/seed  
**Đánh giá chính:** E0 v2, 1.800 episodes (100 episodes/cặp/chế độ)

## 1. Mục tiêu và phạm vi

E0 là baseline nhằm (i) tái lập quy trình huấn luyện MAPPO Self-Play, (ii) đánh giá khả năng phối hợp Self-Play/cross-play của các checkpoint độc lập, (iii) phân tích ảnh hưởng của vai trò Player 0/Player 1 và quy tắc chọn action, (iv) lưu scripts, logs, số liệu, biểu đồ và SHA-256 để tăng khả năng tái lập.

Đây là **đánh giá AI–AI**, không dùng Human–Human data trong pipeline E0 và **chưa có human evaluation**. Các cặp khác seed là cross-play giữa **ba checkpoint được huấn luyện bằng cùng một thiết lập**, không nên gọi là đánh giá tổng quát trên một tập human/unseen partner đa dạng.

## 2. Thiết lập thí nghiệm

| Thành phần | Thiết lập |
|---|---|
| Upstream | [sjtu-marl/ZSC-Eval](https://github.com/sjtu-marl/ZSC-Eval), commit `f940869afc42b688332a385892d8dbb57a190f95` |
| Environment | Overcooked `new`, layout `cramped_room` |
| Training | MAPPO Self-Play, seeds 1, 2, 3; 10M environment steps/seed |
| Training horizon | 400 steps/episode; 50 rollout threads; 15 PPO epochs |
| Training runtime/platform | Kaggle; Python 3.9.23, PyTorch 2.5.1, CUDA 11.8; 2 × Tesla T4 available (không xác nhận cả 2 được sử dụng) |
| Evaluation v1 (lịch sử) | Deterministic 9 ordered pairs × 50 episodes = 450 episodes; Random × Random 50 episodes |
| **Evaluation v2 (chính)** | **9 ordered pairs × 2 modes × 100 episodes = 1.800 episodes** |
| Evaluation v2 protocol | 400 steps/episode; `eval_seed=2026`; `n_eval_rollout_threads=2`; vai trò Player 0/1 cố định |
| Modes | Deterministic (`--eval_stochastic` không bật) / stochastic (bật `--eval_stochastic`) |
| Primary metric | Episodic **sparse reward** (không trộn shaped reward vào cross-play score) |
| Inference/checkpoints | Checkpoint tại bước 10M cho mỗi seed, không cập nhật trọng số khi evaluation |

Chạy Evaluation v2 trên Kaggle mất khoảng **37,80 phút** theo log notebook `e0-evaluation-fixed.ipynb`. Dữ liệu gốc xuất từ Kaggle gồm `episode_rewards.csv`, `evaluation_summary.csv`, các file `_episodes.json` và log từng cấu hình.

### 2.1. Phương pháp thống kê

- Mean và **sample standard deviation** (`ddof=1`) trên 100 episodic sparse rewards của mỗi cấu hình.
- **Bootstrap percentile CI 95%** cho mean: 10.000 lần resample có hoàn lại, mỗi lần lấy 100 rewards trong cùng cấu hình; RNG seed có kiểm soát trong script hậu xử lý.
- `n_unique_rewards`: số giá trị episodic sparse reward phân biệt trong mỗi cấu hình.
- So sánh deterministic–stochastic: `Δ = mean_stochastic − mean_deterministic`; bootstrap chênh lệch dùng các phân phối bootstrap độc lập theo mode (xem `deterministic_vs_stochastic.csv`).
- Đơn vị lấy mẫu bootstrap là **episode** trong cùng một protocol/checkpoint. CI **không** phản ánh bất định do lấy mẫu từ quần thể người hoặc unseen partner mới.

## 3. Huấn luyện: Runtime và learning curves

| Run | Environment steps | Runtime (giây) | Runtime (giờ) |
|---|---:|---:|---:|
| Seed 1 | 10.000.000 | 11.328,74 | 3,147 |
| Seed 2 | 10.000.000 | 12.395,34 | 3,443 |
| Seed 3 | 10.000.000 | 11.268,54 | 3,130 |
| **Tổng ba runs** | **30.000.000** | **34.992,62** | **9,720** |

Tổng thời gian trên là **tổng thời lượng từng run**, không tự động tương đương wall-clock time nếu chạy song song. Pilot 1M mất khoảng **18,53 phút** theo ghi chép; log pilot gốc không còn đầy đủ.

### 3.1. Sparse learning curve — ba seeds, mean ± std

![Sparse learning curve](../results/evaluation/v2/learning_curve_sparse_mean_std.png)

*Hình 1. Sparse reward ghi nhận từ **training rollouts** trên 3 seeds; đường biểu diễn mean, dải là **mean ± sample std giữa 3 seeds** (không phải CI evaluation).*

### 3.2. Shaped learning curve — ba seeds, mean ± std

![Shaped learning curve](../results/evaluation/v2/learning_curve_shaped_mean_std.png)

*Hình 2. Shaped reward ghi nhận từ **training rollouts** trên 3 seeds; đường biểu diễn mean, dải là **mean ± sample std giữa 3 seeds**.*

Cả hai biểu đồ được trích xuất từ TensorBoard training logs, mỗi seed có **51 logged points** ở mỗi metric, từ khoảng **20.000 tới 10.000.000 environment steps**. Các chuỗi được căn chỉnh **bằng nội suy tuyến tính chỉ trong miền chung**, rồi tính mean và sample std (`ddof=1`) **qua ba seeds**, chứ không phải độ lệch chuẩn của reward 100 episodes/cặp. Dữ liệu và provenance: `results/evaluation/v2/learning_curve_mean_std.csv`, `learning_curve_sources.json`. Shaped reward dùng để theo dõi quá trình học; **cross-play score vẫn là sparse reward**.

**Lưu ý đọc hình (Review 07):** tại một vài mốc, đặc biệt gần 9 triệu steps, dải mean + std có thể vượt mốc 240. Đây là phép cộng thống kê mean và sample std trên **3 đường training rollout reward**, không phải phần thưởng đánh giá của một episode vượt ngưỡng 240.

## 4. Evaluation v2: Kết quả 1.800 episodes

### 4.1. Thống kê đầy đủ

| Mode | Player 0 | Player 1 | Mean | Std | Bootstrap CI 95% | Unique rewards |
|---|---|---|---:|---:|---|---:|
| deterministic | Seed 1 | Seed 1 | 240.00 | 0.00 | [240.00, 240.00] | 1 |
| deterministic | Seed 1 | Seed 2 | 240.00 | 0.00 | [240.00, 240.00] | 1 |
| deterministic | Seed 1 | Seed 3 | 210.00 | 0.00 | [210.00, 210.00] | 1 |
| deterministic | Seed 2 | Seed 1 | 240.00 | 0.00 | [240.00, 240.00] | 1 |
| deterministic | Seed 2 | Seed 2 | 240.00 | 0.00 | [240.00, 240.00] | 1 |
| deterministic | Seed 2 | Seed 3 | 240.00 | 0.00 | [240.00, 240.00] | 1 |
| deterministic | Seed 3 | Seed 1 | 210.00 | 0.00 | [210.00, 210.00] | 1 |
| deterministic | Seed 3 | Seed 2 | 20.00 | 0.00 | [20.00, 20.00] | 1 |
| deterministic | Seed 3 | Seed 3 | 240.00 | 0.00 | [240.00, 240.00] | 1 |
| stochastic | Seed 1 | Seed 1 | 239.60 | 2.81 | [239.00, 240.00] | 2 |
| stochastic | Seed 1 | Seed 2 | 239.40 | 4.22 | [238.50, 240.00] | 2 |
| stochastic | Seed 1 | Seed 3 | 214.60 | 14.66 | [211.70, 217.40] | 5 |
| stochastic | Seed 2 | Seed 1 | 238.90 | 6.95 | [237.40, 240.00] | 4 |
| stochastic | Seed 2 | Seed 2 | 235.70 | 28.82 | [229.00, 240.00] | 4 |
| stochastic | Seed 2 | Seed 3 | 237.90 | 10.38 | [235.60, 239.60] | 4 |
| stochastic | Seed 3 | Seed 1 | 215.50 | 17.25 | [212.00, 218.80] | 6 |
| stochastic | Seed 3 | Seed 2 | 232.30 | 13.09 | [229.70, 234.80] | 3 |
| stochastic | Seed 3 | Seed 3 | 239.80 | 2.00 | [239.40, 240.00] | 2 |

Nguồn: `results/evaluation/v2/episode_rewards.csv` (1.800 dòng), `results/evaluation/v2/evaluation_summary_100.csv` (18 nhóm). `evaluation_summary.csv` là thống kê gốc từ Kaggle; file `_100.csv` bổ sung bootstrap CI 95%.

### 4.2. So sánh deterministic–stochastic theo từng cặp có thứ tự

| Player 0 × Player 1 | Deterministic mean | Stochastic mean | Δ (Stoch − Det) |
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

**Diễn giải theo Review 07 (04/12/2026):**

- **Lấy stochastic làm chuẩn đánh giá từ M1.** SP × SP đạt **239,6 / 235,7 / 239,8** tương ứng Seeds 1/2/3. Sáu ordered cross-play khác seed đạt từ **214,6 đến 239,4**.
- **Seed 3 × Seed 2:** deterministic **20,0 ± 0,0**, stochastic **232,3 ± 13,09**; Δ = **+212,3**, bootstrap CI 95% của hiệu số **[209,7; 214,8]**. Sự chênh lệch mạnh phù hợp với giải thích **kẹt do lựa chọn argmax trong deterministic**, thay vì khẳng định xung đột quy ước cố hữu giữa hai chính sách. Để nhận diện cơ chế chính xác vẫn cần xem trajectory.
- **Bất đối xứng theo vai trò giảm mạnh ở stochastic:** Seed 2 × Seed 3 = **237,9**, Seed 3 × Seed 2 = **232,3**, thay vì **240** và **20** ở deterministic.
- **Khoảng cách cross-play còn nhất quán:** Seed 1 × Seed 3 = **214,6** và chiều đảo = **215,5**. Theo Review 07, đây là trường hợp lệch quy ước đáng chú ý hơn ô deterministic = 20; chưa có bằng chứng để quy kết nguyên nhân ở cấp hành động.
- **Giới hạn diễn giải:** deterministic có 1 reward duy nhất trong mỗi cặp (100/100 episodes giống nhau), nên `std=0`/CI điểm chỉ phản ánh giao thức hiện tại. Stochastic thay đổi độ phân tán giữa các cặp; ví dụ Seed 2 × Seed 2 = **235,7 ± 28,82**. Bootstrap CI mô tả bất định có điều kiện trên protocol, không chứng minh khả năng phối hợp với người thật hoặc unseen partner đa dạng.

Bảng hiệu số và bootstrap CI đầy đủ: `results/evaluation/v2/deterministic_vs_stochastic.csv`; không coi CI là kiểm định nhân quả cho cơ chế argmax.

### 4.3. Cross-play heatmaps

**Hàng = Player 0; cột = Player 1.** Mỗi ô ghi mean ± sample std trên 100 episodes.

![Deterministic cross-play heatmap](../results/evaluation/v2/crossplay_heatmap_deterministic_100.png)

![Stochastic cross-play heatmap](../results/evaluation/v2/crossplay_heatmap_stochastic_100.png)

### 4.4. So sánh với Evaluation v1

Lần Evaluation trước dùng **deterministic, 50 episodes/cặp**; các cặp Self-Play đều đạt 240 và ma trận cross-play ghi nhận các ô 210, 20 hoặc 240. v2 mở rộng lên **100 episodes/cặp trong hai chế độ**, giúp quan sát biến thiên khi sampling hành động. **Không gộp 50 episodes của v1 với 100 episodes của v2** để tính mean/CI.

Dữ liệu lịch sử: `results/evaluation/sp_selfplay.csv`, `crossplay_3x3.csv`, `crossplay_episodes.csv` (nếu đã lưu).

## 5. Random × Random: Xác minh reward âm

Ở baseline v1, hai agent độc lập chọn đều trên 6 primitive actions, seed `2026`, 50 episodes × 400 steps. Script random chạy **trực tiếp MDP** (khác với cross-play thông qua ZSC-Eval runner).

| Chỉ số | Kết quả |
|---|---:|
| Episodes | 50 |
| Mean reward | **−0.80** |
| Sample std | **2.7405** |
| Min / Max | **−10 / 0** |
| Episodes có reward −10 | **1, 5, 21, 36** (4/50 = 8%) |
| Episodes có reward 0 | **46/50 = 92%** |

**Xác minh mã nguồn:** hàm `get_recipe_value()` trong `zsceval/envs/overcooked_new/src/overcooked_ai_py/mdp/overcooked_mdp.py` trả `−10` nếu một recipe được giao **không nằm trong `state.all_orders`**. File layout `cramped_room.layout` khai báo `start_all_orders` là recipe **3 hành**. Cơ chế này giải thích hợp lý các episodes nhận reward âm và loại trừ suy đoán rằng sparse reward bắt buộc không âm.

**Giới hạn chứng cứ:** `random_episodes.csv` chỉ có tổng reward theo episode (episode, reward, steps), **không chứa timestep/action/recipe tại thời điểm giao soup**. Vì vậy ta xác nhận **episode nào nhận −10** và **cơ chế phạt trong source**, nhưng chưa thể chỉ ra chính xác hành động cụ thể nào gây phạt. Không cần chạy lại baseline để khẳng định các thống kê đã lưu; replay chi tiết chỉ cần nếu cô yêu cầu bằng chứng ở cấp timestep.

**Dữ liệu:** `results/evaluation/random_baseline.csv` và `results/evaluation/random_episodes.csv` (copy file episode CSV vào repo nếu chưa có). Khi so sánh với MAPPO, cần lưu ý MDP baseline và runner evaluation chưa được chứng minh đồng nhất hoàn toàn mọi cấu hình.

## 6. Tính toàn vẹn checkpoint (SHA-256)

Đã hash **3 actor checkpoints** và **3 `policy_config.pkl`** từ file trên Windows; thuật toán SHA-256.

| Seed | Actor checkpoint SHA-256 | Policy config SHA-256 |
|---|---|---|
| Seed 1 | `df51024f143ba0205790f57f49479bd0d407624f96222087db8a800d8242929a` | `76886a1443e1f872c0d7cad2f9bce20ba9cc21603bed4743b18570a58e1ecf2e` |
| Seed 2 | `f1de72086c93a7330d7526d0c202885daf698cfbdd7a796c485105606b6e16f9` | `eb0a942c4727cffc384f57a630155678ecf9b82a1c0e9c975283d265c4ab7462` |
| Seed 3 | `ddc81dcdd9b07322caf424fc1ea62d75bf706d81d9ca6da8a025b2becb063a1b` | `a9b7a17a6e8df623de2bb75c2103109136d81d0aae7a1bf1112046afe7de0b5d` |

Machine-readable: `results/evaluation/v2/checkpoint_sha256.json` và `checkpoint_sha256.csv`. Các hash nhận được không chứng minh một mình tính tái lập; cần lưu cùng phiên bản code, config, environment và checkpoint bytes.

## 7. Scripts, thay đổi so với upstream và tái lập

**Scripts cần lưu:**

| File | Vai trò |
|---|---|
| `scripts/eval_crossplay_v2.py` | Bản patched ZSC-Eval evaluation script đã chạy trong Kaggle; cố định agent→player roles; xuất reward từng episode |
| `scripts/complete_e0_v2.py` | Kiểm tra 1.800 rewards, tính thống kê/bootstrap/CI, bảng so sánh và heatmaps, hash checkpoint, cập nhật tài liệu |
| `scripts/plot_learning_curves_v2.py` | Trích TensorBoard sparse + shaped, nội suy, vẽ mean ± std |
| `scripts/verify_negative_reward.py` | Script hỗ trợ replay sâu Random × Random (tùy chọn; chưa chạy trong protocol đã báo cáo) |

**Các thay đổi so với ZSC-Eval gốc** (commit `f940869afc42b688332a385892d8dbb57a190f95`):

1. Sửa `eval.py` thành `eval_crossplay_v2.py`: thay mapping **đảo vai trò trong nửa số rollout threads** thành luôn `agent0 → Player 0`, `agent1 → Player 1`, đồng thời đồng bộ thứ tự featurization. Mục tiêu là đánh giá đúng **ordered pairs**.
2. Nhận output per-episode từ `runner.evaluate_with_multi_policy()` và lưu `*_episodes.json` (sau đó tổng hợp `episode_rewards.csv`); upstream thông thường lưu giá trị tổng hợp.
3. Chạy hai chế độ thông qua flag **sẵn có** `--eval_stochastic` (không phải huấn luyện mô hình mới); thêm lập trình hậu xử lý, heatmaps, bootstrap CI và hashes.
4. **Không thay đổi** MAPPO training, kiến trúc actor, checkpoint hoặc luật reward/transition của Overcooked.

Mô tả thay đổi và SHA-256 script: `results/evaluation/v2/eval_source_modifications.md`. Đây là **change description**, **chưa phải file `git diff` nguyên văn**. Notebook Evaluation v2: [`notebooks/e0-evaluation-fixed.ipynb`](../notebooks/e0-evaluation-fixed.ipynb). Minh chứng dữ liệu/scripts E0 v2: [commit `5b05b40`](https://github.com/datachain-uit/CN-24521648-ThaoNTP-ThuyVX/commit/5b05b4031b9257b45ad32edd649e702d1b507ad1).

**Đường dẫn sản phẩm chính** tính từ `E0_Environment_Setup_and_Baseline_Evaluation/ZSC_Eval/`:

- **Raw evaluation:** `results/evaluation/v2/episode_rewards.csv`, `evaluation_summary.csv`, các JSON và log cho từng cặp.
- **Processed evaluation:** `results/evaluation/v2/evaluation_summary_100.csv`, `deterministic_vs_stochastic.csv`, `crossplay_heatmap_deterministic_100.png`, `crossplay_heatmap_stochastic_100.png`.
- **Learning curves:** `results/evaluation/v2/learning_curve_sparse_mean_std.png`, `learning_curve_shaped_mean_std.png`, `learning_curve_mean_std.csv`, `learning_curve_sources.json`.
- **Reproducibility:** `results/evaluation/v2/checkpoint_sha256.json`, `checkpoint_sha256.csv`, `evaluation_protocol_v2.json`, `eval_source_modifications.md`.
- **Báo cáo:** `reports/E0_Report.md`; tài liệu hướng dẫn `README.md`.

Tái lập hậu xử lý trên JupyterLab Windows: sử dụng `complete_e0_v2.py` với `E0_Evaluation_V2_Complete.zip` và TensorBoard logs/checkpoints gốc, **không cần huấn luyện hay chạy lại 1.800 episodes**. Cần lưu ý script này **tự chèn/cập nhật khối nội dung tự động** trong README/report; bản đã biên tập này không chứa khối đánh dấu nên nếu chạy lại sẽ bị chèn thêm nội dung và trùng lặp. **Sao lưu bản báo cáo trước khi tái chạy.**

## 8. Kết luận, giới hạn và các bước còn lại

E0 cho thấy 3 checkpoint MAPPO SP đạt mức sparse reward cao khi tự phối hợp, nhưng cross-play phụ thuộc vào **cặp chính sách, vai trò player và chế độ chọn action**. Trường hợp Seed 3 × Seed 2 biến đổi rất lớn giữa deterministic và stochastic là một phát hiện thực nghiệm cần phân tích sâu bằng trajectory; không phải bằng chứng trực tiếp về human adaptability.

**Giới hạn:** (i) chỉ có 3 training seeds và cùng training setup, (ii) deterministic dùng start/protocol cố định nên lặp 100 episodes không tạo thêm đa dạng hành vi, (iii) bootstrap CI có điều kiện theo protocol hiện tại, (iv) baseline random chạy qua MDP trực tiếp, (v) pilot thiếu log gốc, và (vi) **chưa có human study**.
