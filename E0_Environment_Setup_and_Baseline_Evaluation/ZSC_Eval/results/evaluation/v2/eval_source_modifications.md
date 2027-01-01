# Thay đổi mã nguồn Evaluation so với ZSC-Eval gốc

Nguồn: https://github.com/sjtu-marl/ZSC-Eval, commit `f940869afc42b688332a385892d8dbb57a190f95`.

**Đây là bản sao `eval.py`; không sửa source huấn luyện, checkpoint hoặc dynamics.**

1. **Role mapping cố định**: trong vòng lặp các rollout thread sau, thay `(env,1) -> agent0` và `(env,0) -> agent1` bằng `(env,0) -> agent0` và `(env,1) -> agent1`. Điều này giữ mỗi ô ma trận là một **ordered pair**. Nguồn gốc đảo roles theo nửa số rollout threads.
2. **Xuất reward per episode**: gọi `runner.evaluate_with_multi_policy()` lấy dictionary chứa danh sách `eval_ep_sparse_r`, rồi xuất `*_episodes.json` trước khi ZSC-Eval gốc chỉ lưu các giá trị trung bình.
3. **Deterministic/stochastic**: sử dụng flag gốc `--eval_stochastic` để thay đổi quy tắc chọn action, không sửa actor.
4. **W&B**: CLI của repo gốc dùng `--use_wandb` theo kiểu `store_false` để tắt W&B.
5. **Không thay đổi**: checkpoints, MAPPO, Overcooked transition/reward rules, episode horizon (400).

SHA-256 của script evaluation thực tế: `59c48e9bb5959145257e40ebcfcec32fb01b0100cf33b72d44cb12dff3b9292d`.

Cần lưu file `scripts/eval_crossplay_v2.py` và notebook `notebooks/e0-evaluation-fixed.ipynb` khi push.
