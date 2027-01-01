#!/usr/bin/env python3
"""Finish E0 v2 using the REAL Kaggle notebook outputs (no model evaluation).

Input: E0_Evaluation_V2_Complete.zip, created by e0-evaluation-fixed.ipynb.
Output: 18-row sparse reward CI summary, 9-pair comparison, two heatmaps,
        learning curves from local TensorBoard, SHA-256, README and report update.

Needs numpy, pandas, matplotlib and tensorboard on Windows.
"""
from __future__ import annotations
import argparse
import difflib
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOURCE_COMMIT = "f940869afc42b688332a385892d8dbb57a190f95"
BOOTSTRAP = 10_000
MARKER_BEGIN = "<!-- E0_V2_REPORT_START -->"
MARKER_END = "<!-- E0_V2_REPORT_END -->"


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def import_zip(zip_path: Path, destination: Path):
    if not zip_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy ZIP Kaggle: {zip_path}")
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(zip_path) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        hits = [m.filename for m in members if Path(m.filename).name == 'episode_rewards.csv']
        if len(hits) != 1:
            raise RuntimeError(f"ZIP phải có đúng một episode_rewards.csv; tìm thấy: {hits}")
        prefix = hits[0][:-len('episode_rewards.csv')]
        for m in members:
            name = m.filename
            if not name.startswith(prefix):
                continue
            relative = Path(name[len(prefix):])
            if not relative.parts or relative.is_absolute() or '..' in relative.parts:
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m, 'r') as source, target.open('wb') as out:
                shutil.copyfileobj(source, out)
    print('ZIP extracted:', destination)


def calculate_statistics(out: Path):
    raw_path = out / "episode_rewards.csv"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Thiếu {raw_path}; tải đúng ZIP E0_Evaluation_V2_Complete.zip")
    df = pd.read_csv(raw_path)
    required = {"mode", "seed_a", "seed_b", "episode", "sparse_reward", "eval_seed"}
    if not required.issubset(df.columns):
        raise ValueError(f"Sai schema episode_rewards.csv; thiếu: {required - set(df.columns)}")
    if len(df) != 1800:
        raise ValueError(f"Cần 1800 episodes, đang có {len(df)}")
    if df.duplicated(["mode", "seed_a", "seed_b", "episode"]).any():
        raise ValueError("Reward CSV bị trùng episode trong cùng cấu hình")
    if not np.isfinite(pd.to_numeric(df.sparse_reward, errors='coerce')).all():
        raise ValueError("Có reward không phải số thực hữu hạn")
    if set(df['mode'].unique()) != {'deterministic','stochastic'}:
        raise ValueError(f"Sai mode: {df['mode'].unique()}")
    if set(map(int,df['eval_seed'].unique())) != {2026}:
        raise ValueError(f"Expected eval_seed 2026, found {df.eval_seed.unique()}")
    expected = {(m,a,b) for m in ('deterministic','stochastic') for a in (1,2,3) for b in (1,2,3)}
    grouped = df.groupby(['mode','seed_a','seed_b'], sort=True)
    actual = {(str(mode),int(a),int(b)) for mode,a,b in grouped.groups}
    if actual != expected:
        raise ValueError(f"Missing/extra groups: expected {expected}, got {actual}")

    rows, bootstrap_means = [], {}
    for index, ((mode, a, b), grp) in enumerate(grouped):
        a,b = int(a),int(b)
        if len(grp) != 100 or set(grp.episode.astype(int)) != set(range(1,101)):
            raise ValueError(f"{mode} {a}x{b}: episodes không đầy đủ (1...100)")
        rewards = grp.sort_values('episode')['sparse_reward'].to_numpy(dtype=float)
        rng = np.random.default_rng(2026 + index)
        replicates = rng.choice(rewards, size=(BOOTSTRAP,100), replace=True).mean(axis=1)
        ci_low, ci_high = np.quantile(replicates, [.025,.975])
        bootstrap_means[(mode,a,b)] = replicates
        rows.append({
            'mode':mode, 'seed_a':a, 'seed_b':b,
            'agent0':f'seed{a}', 'agent1':f'seed{b}',
            'pair_type':'SP' if a==b else 'XP',
            'metric':'sparse', 'n_episodes':100,
            'mean':float(np.mean(rewards)), 'std':float(np.std(rewards,ddof=1)),
            'bootstrap_ci95_low':float(ci_low), 'bootstrap_ci95_high':float(ci_high),
            'n_unique_rewards':int(np.unique(rewards).size)
        })
    summary = pd.DataFrame(rows).sort_values(['mode','seed_a','seed_b'])
    summary.to_csv(out/'evaluation_summary_100.csv', index=False)
    # Compatibility alias with the Kaggle notebook's original output.
    # Keep the original evaluation_summary.csv unchanged.
    comparison = []
    for a in (1,2,3):
        for b in (1,2,3):
            d = summary[(summary['mode']=='deterministic') & (summary.seed_a==a) & (summary.seed_b==b)].iloc[0]
            s = summary[(summary['mode']=='stochastic') & (summary.seed_a==a) & (summary.seed_b==b)].iloc[0]
            diff_draws = bootstrap_means[('stochastic',a,b)] - bootstrap_means[('deterministic',a,b)]
            delta_low,delta_high = np.quantile(diff_draws,[.025,.975])
            comparison.append({
                'agent0':f'seed{a}', 'agent1':f'seed{b}',
                'deterministic_mean':float(d['mean']),
                'deterministic_std':float(d['std']),
                'deterministic_ci95_low':float(d['bootstrap_ci95_low']),
                'deterministic_ci95_high':float(d['bootstrap_ci95_high']),
                'deterministic_unique_rewards':int(d['n_unique_rewards']),
                'stochastic_mean':float(s['mean']),
                'stochastic_std':float(s['std']),
                'stochastic_ci95_low':float(s['bootstrap_ci95_low']),
                'stochastic_ci95_high':float(s['bootstrap_ci95_high']),
                'stochastic_unique_rewards':int(s['n_unique_rewards']),
                'delta_stochastic_minus_deterministic':float(s['mean']-d['mean']),
                'delta_ci95_low':float(delta_low),
                'delta_ci95_high':float(delta_high)
            })
    pd.DataFrame(comparison).to_csv(out/'deterministic_vs_stochastic.csv', index=False)
    for mode in ('deterministic','stochastic'):
        part = summary[summary['mode']==mode]
        means=part.pivot(index='seed_a',columns='seed_b',values='mean').reindex(index=[1,2,3],columns=[1,2,3])
        stdev=part.pivot(index='seed_a',columns='seed_b',values='std').reindex(index=[1,2,3],columns=[1,2,3])
        means.to_csv(out/f'crossplay_3x3_{mode}_100.csv')
        fig,ax=plt.subplots(figsize=(7.7,6))
        image=ax.imshow(means.to_numpy(), cmap='Blues', vmin=0, vmax=250)
        ax.set_xticks(range(3), [f'Seed {i}' for i in (1,2,3)])
        ax.set_yticks(range(3), [f'Seed {i}' for i in (1,2,3)])
        ax.set_xlabel('Player 1 policy')
        ax.set_ylabel('Player 0 policy')
        ax.set_title(f'E0 cross-play — {mode}, 100 episodes/pair')
        for i in range(3):
            for j in range(3):
                value,sd=means.iloc[i,j],stdev.iloc[i,j]
                ax.text(j,i,f'{value:.1f}\n± {sd:.1f}',ha='center',va='center',
                        fontsize=10,color='white' if value>150 else 'black')
        fig.colorbar(image, ax=ax, label='Mean episodic sparse reward')
        fig.tight_layout()
        fig.savefig(out/f'crossplay_heatmap_{mode}_100.png', dpi=200)
        plt.close(fig)
    print('Statistics:',len(df),'episodes /',len(summary),'groups /',len(comparison),'comparison pairs')
    return summary


def checkpoints(root: Path, out: Path):
    entries={}
    for seed in (1,2,3):
        directory=root/'checkpoints'/f'seed{seed}'
        actor=directory/'actor_periodic_10000000.pt'
        config=directory/'policy_config.pkl'
        for file in (actor,config):
            if not file.is_file():
                raise FileNotFoundError(f'Checkpoint/config missing: {file}')
        entries[f'seed{seed}']={
            'actor_path':str(actor.relative_to(root)),
            'actor_bytes':actor.stat().st_size,
            'actor_sha256':sha256(actor),
            'policy_config_path':str(config.relative_to(root)),
            'policy_config_sha256':sha256(config)
        }
    if len({item['actor_sha256'] for item in entries.values()}) != 3:
        raise ValueError('CẢNH BÁO: ba checkpoint actor có SHA-256 trùng nhau!')
    data={'hash_algorithm':'SHA-256','checkpoints':entries}
    (out/'checkpoint_sha256.json').write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
    rows=[dict(seed=seed,**v) for seed,v in entries.items()]
    pd.DataFrame(rows).to_csv(out/'checkpoint_sha256.csv',index=False)
    print('SHA-256 recorded for three actor checkpoints and policy_config files')
    return data


def source_changes(out: Path, root:Path):
    modified = out/'eval_crossplay_v2.py'
    src = root/'scripts'/'eval_crossplay_v2.py'
    if modified.is_file():
        shutil.copy2(modified,src)
    elif src.is_file():
        shutil.copy2(src,modified)
    else:
        raise FileNotFoundError('Cần eval_crossplay_v2.py trong ZIP Kaggle để lưu script đánh giá chính xác đã chạy')
    code=src.read_text(encoding='utf-8')
    expected_fragments=['map_ea2p[(e, 0)] = all_args.agent0_policy_name',
                        'map_ea2p[(e, 1)] = all_args.agent1_policy_name',
                        'episode_data = runner.evaluate_with_multi_policy()',
                        'json.dump({']
    if not all(x in code for x in expected_fragments):
        raise ValueError('eval_crossplay_v2.py không khớp với sửa đổi trong notebook m đã chạy')
    description=f'''# Thay đổi mã nguồn Evaluation so với ZSC-Eval gốc\n\nNguồn: https://github.com/sjtu-marl/ZSC-Eval, commit `{SOURCE_COMMIT}`.\n\n**Đây là bản sao `eval.py`; không sửa source huấn luyện, checkpoint hoặc dynamics.**\n\n1. **Role mapping cố định**: trong vòng lặp các rollout thread sau, thay `(env,1) -> agent0` và `(env,0) -> agent1` bằng `(env,0) -> agent0` và `(env,1) -> agent1`. Điều này giữ mỗi ô ma trận là một **ordered pair**. Nguồn gốc đảo roles theo nửa số rollout threads.\n2. **Xuất reward per episode**: gọi `runner.evaluate_with_multi_policy()` lấy dictionary chứa danh sách `eval_ep_sparse_r`, rồi xuất `*_episodes.json` trước khi ZSC-Eval gốc chỉ lưu các giá trị trung bình.\n3. **Deterministic/stochastic**: sử dụng flag gốc `--eval_stochastic` để thay đổi quy tắc chọn action, không sửa actor.\n4. **W&B**: CLI của repo gốc dùng `--use_wandb` theo kiểu `store_false` để tắt W&B.\n5. **Không thay đổi**: checkpoints, MAPPO, Overcooked transition/reward rules, episode horizon (400).\n\nSHA-256 của script evaluation thực tế: `{sha256(src)}`.\n\nCần lưu file `scripts/eval_crossplay_v2.py` và notebook `notebooks/e0-evaluation-fixed.ipynb` khi push.\n'''
    (out/'eval_source_modifications.md').write_text(description,encoding='utf-8')
    return sha256(src)


def update_docs(root:Path,out:Path,summary,hashes):
    rows=[]
    for mode in ('deterministic','stochastic'):
        for a in (1,2,3):
            for b in (1,2,3):
                x=summary[(summary['mode']==mode)&(summary.seed_a==a)&(summary.seed_b==b)].iloc[0]
                rows.append(f"| {mode} | Seed {a} | Seed {b} | {x['mean']:.2f} | {x['std']:.2f} | [{x['bootstrap_ci95_low']:.2f}, {x['bootstrap_ci95_high']:.2f}] | {int(x['n_unique_rewards'])} |")
    hrows=[]
    for seed in (1,2,3):
        x=hashes['checkpoints'][f'seed{seed}']
        hrows.append(f"| Seed {seed} | `{x['actor_sha256']}` | `{x['policy_config_sha256']}` |")
    extra='''\n### Biểu đồ và dữ liệu v2\n\n- [Sparse learning curve: 3 seeds, mean ± std](results/evaluation/v2/learning_curve_sparse_mean_std.png)\n- [Shaped learning curve: 3 seeds, mean ± std](results/evaluation/v2/learning_curve_shaped_mean_std.png)\n- [Deterministic cross-play heatmap](results/evaluation/v2/crossplay_heatmap_deterministic_100.png)\n- [Stochastic cross-play heatmap](results/evaluation/v2/crossplay_heatmap_stochastic_100.png)\n- `results/evaluation/v2/episode_rewards.csv` — 1.800 sparse reward observations\n- `results/evaluation/v2/evaluation_summary_100.csv`, `results/evaluation/v2/deterministic_vs_stochastic.csv`\n- `results/evaluation/v2/checkpoint_sha256.json`, `results/evaluation/v2/eval_source_modifications.md`\n- `scripts/complete_e0_v2.py`, `scripts/eval_crossplay_v2.py`, `scripts/plot_learning_curves_v2.py`, `scripts/verify_negative_reward.py`\n'''
    doc=f'''## E0 v2 — Kết quả đánh giá bổ sung (26/11/2026)\n\n**Trạng thái hiện tại:** Huấn luyện 3 seeds × 10 triệu steps đã hoàn thành. Kết quả dưới đây là **đánh giá mới 100 episodes/cặp/chế độ**; các bảng 50 episodes ở phần lịch sử là của thí nghiệm trước.\n\n### Giao thức\n\n- 9 **ordered pairs** (Player 0, Player 1) × 2 modes (deterministic/stochastic) × 100 episodes = **1.800 episodes**, horizon 400, `cramped_room`, Overcooked `new`, evaluation seed 2026.\n- Mean episodic sparse reward, sample std (`ddof=1`), bootstrap percentile CI 95% (10.000 resamples/100 episode rewards), số giá trị reward khác nhau.\n- Delta stochastic − deterministic sử dụng bootstrap độc lập theo chế độ để mô tả độ bất định của hiệu số mean.\n- Chế độ deterministic có thể cho CI co về một điểm vì chính sách hành động cố định và trạng thái bắt đầu như nhau; không được diễn giải đó là tính ổn định trên unseen partners.\n\n### Kết quả sparse reward\n\n| Mode | Player 0 | Player 1 | Mean | Std | Bootstrap CI 95% | Unique rewards |\n|---|---|---|---:|---:|---|---:|\n'''+"\n".join(rows)+'''\n\n### SHA-256 checkpoint và policy config\n\n| Seed | Actor checkpoint | Policy config |\n|---|---|---|\n'''+"\n".join(hrows)+f'''\n\n### Reproducibility và khác biệt với upstream\n\n- ZSC-Eval commit gốc: `{SOURCE_COMMIT}`.\n- Trong `scripts/eval_crossplay_v2.py`, mapping được sửa để cố định thứ tự player, và xuất reward từng episode; **không thay đổi model hay reward dynamics**. Xem `results/evaluation/v2/eval_source_modifications.md`.\n- Hai chế độ khác nhau qua flag có sẵn `--eval_stochastic`; không huấn luyện lại.\n- `learning_curve_mean_std.csv` căn chỉnh bước trên đoạn chung và nội suy tuyến tính được ghi trong `learning_curve_sources.json`; mean ± sample std tính qua 3 seeds.\n- Random × Random baseline trước đó có mean **−0.80**, std **2.74** (50 episodes). Ở `overcooked_new`, `get_recipe_value()` trả **−10** cho soup không thuộc `state.all_orders`; `cramped_room` định nghĩa order hợp lệ là súp 3 hành. **Phải đối chiếu replay trace `random_negative_reward_trace.csv`** để xác nhận episode cụ thể.\n- Chưa có human evaluation; 3 seeds không phải 100 đối tác độc lập.\n'''
    for name,ext in ((root/'README.md',extra), (root/'reports'/'E0_Report.md', '''\n### Các hình minh họa\n\n![Sparse learning curve](../results/evaluation/v2/learning_curve_sparse_mean_std.png)\n\n![Shaped learning curve](../results/evaluation/v2/learning_curve_shaped_mean_std.png)\n\n![Cross-play deterministic](../results/evaluation/v2/crossplay_heatmap_deterministic_100.png)\n\n![Cross-play stochastic](../results/evaluation/v2/crossplay_heatmap_stochastic_100.png)\n''')):
        if not name.is_file():
            raise FileNotFoundError(f'Cần tài liệu có sẵn: {name}')
        original=name.read_text(encoding='utf-8')
        body=doc+ext
        if MARKER_BEGIN in original and MARKER_END in original:
            before,rest=original.split(MARKER_BEGIN,1)
            _,after=rest.split(MARKER_END,1)
            revised=before+MARKER_BEGIN+'\n'+body+'\n'+MARKER_END+after
        else:
            lines=original.splitlines(keepends=True)
            if not lines or not lines[0].startswith('# '):
                raise ValueError(f'Expected first line Markdown H1: {name}')
            revised=lines[0]+'\n'+MARKER_BEGIN+'\n'+body+'\n'+MARKER_END+'\n\n'+''.join(lines[1:])
        name.write_text(revised,encoding='utf-8')
        print('UPDATED:', name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip',type=Path, help='Path to E0_Evaluation_V2_Complete.zip downloaded from Kaggle')
    parser.add_argument('--e0-root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--skip-learning-curve',action='store_true',help='Use only when TensorBoard is unavailable; docs will NOT be finalized')
    args=parser.parse_args()
    root=args.e0_root.resolve()
    out=root/'results'/'evaluation'/'v2'
    out.mkdir(parents=True,exist_ok=True)
    if args.zip:
        import_zip(args.zip.resolve(),out)
    summary=calculate_statistics(out)
    hashes=checkpoints(root,out)
    sha=source_changes(out,root)
    protocol={
        'source_commit':SOURCE_COMMIT, 'layout':'cramped_room','overcooked_version':'new',
        'algorithm_name':'population','method':'MAPPO Self-Play checkpoint evaluation',
        'n_pairs':9,'modes':['deterministic','stochastic'],'episodes_per_pair_mode':100,
        'total_episodes':1800,'episode_length':400,'eval_seed':2026,
        'n_eval_rollout_threads':2, 'role_mapping':'fixed ordered pair: agent0 player0 / agent1 player1',
        'bootstrap':'percentile 95% CI, 10000 resamples of 100 episodic sparse rewards',
        'std':'sample, ddof=1','actual_patched_eval_script_sha256':sha
    }
    (out/'evaluation_protocol_v2.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    if args.skip_learning_curve:
        print('WARNING: learning curves skipped; report and README NOT updated')
        return
    from plot_learning_curves_v2 import run as plot_learning_curves
    plot_learning_curves(root,out)
    update_docs(root,out,summary,hashes)
    print('\nDONE: CI95, 9 comparisons, heatmaps, learning curves, SHA256, report, README')
    print('Important: replay random negative rewards separately on Kaggle, then copy trace back to',out)

if __name__=='__main__':
    main()
