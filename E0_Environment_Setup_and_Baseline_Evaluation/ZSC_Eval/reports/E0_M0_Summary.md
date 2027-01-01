# Tóm tắt E0 — MAPPO Self-Play trên Overcooked (M0)

**Thiết lập.** E0 tái lập MAPPO Self-Play trên ZSC-Eval (layout `cramped_room`, Overcooked `new`), huấn luyện **3 seed độc lập × 10 triệu environment steps**; tổng runtime ghi nhận **9,72 giờ**. E0 kiểm chứng pipeline huấn luyện và khả năng tự phối hợp/cross-play giữa các checkpoint, không sử dụng dữ liệu người.

**Đánh giá.** E0 v2 gồm **9 cặp có thứ tự Player 0 × Player 1 × 2 chế độ (deterministic/stochastic) × 100 episodes = 1.800 episodes**. Độ đo chính là episodic sparse reward; thống kê mean, sample std, bootstrap CI 95% và heatmap. Learning curves sparse/shaped phản ánh **training rollout reward**, với dải **mean ± std trên 3 seeds**.

**Kết quả (Review 07).** Ở **stochastic**, SP × SP đạt **239,6 / 235,7 / 239,8**; cross-play khác seed đạt **214,6–239,4**. Cặp Seed 3 × Seed 2 đạt **20,0** ở deterministic nhưng **232,3** ở stochastic (Δ = **+212,3**; bootstrap CI 95% **[209,7; 214,8]**). Kết quả phù hợp với hiện tượng kẹt do argmax ở deterministic, **không đủ chứng minh xung đột quy ước bền vững**. Bất đối xứng theo vai trò giảm còn **237,9 so với 232,3**; chênh lệch còn nhất quán ở cặp Seed 1 ↔ Seed 3 (~**215**). Theo Review 07, **stochastic là giao thức chuẩn từ M1**.

**Sản phẩm và giới hạn.** Đã lưu notebook, script, checkpoint/SHA-256, logs, dữ liệu episode, CI, heatmap và báo cáo; chưa đánh giá với người thật. E0 v2 được cô xác nhận đạt yêu cầu ngày 04/12/2026.

**Minh chứng:** [commit E0 v2 `5b05b40`](https://github.com/datachain-uit/CN-24521648-ThaoNTP-ThuyVX/commit/5b05b4031b9257b45ad32edd649e702d1b507ad1) · [báo cáo](https://github.com/datachain-uit/CN-24521648-ThaoNTP-ThuyVX/blob/main/E0_Environment_Setup_and_Baseline_Evaluation/ZSC_Eval/reports/E0_Report.md) · [kết quả](https://github.com/datachain-uit/CN-24521648-ThaoNTP-ThuyVX/tree/main/E0_Environment_Setup_and_Baseline_Evaluation/ZSC_Eval/results/evaluation/v2).
