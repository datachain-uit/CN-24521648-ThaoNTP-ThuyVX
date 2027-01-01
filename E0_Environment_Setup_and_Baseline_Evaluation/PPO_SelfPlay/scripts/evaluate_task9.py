#!/usr/bin/env python3
"""Task 9 stochastic cross-play using the group's existing E0 v2 evaluator.
Run with the ZSC-Eval Python environment from the group repository root.
"""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
import yaml

COMMIT = 'f940869afc42b688332a385892d8dbb57a190f95'
LAYOUTS = {'random0': 'Forced Coordination', 'random1': 'Coordination Ring',
           'unident_s': 'Asymmetric Advantages'}
SEEDS = (1, 2, 3)
ACTOR = 'actor_periodic_10000000.pt'
EVAL_SEED = 2026


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def get_rewards(path, a, b, episodes):
    data = json.loads(path.read_text(encoding='utf-8'))
    if (data['agent0'], data['agent1']) != (f'seed{a}', f'seed{b}'):
        raise ValueError(f'Unexpected player mapping: {path}')
    values = np.asarray(data['rewards'], dtype=float)
    if values.shape != (episodes,) or not np.isfinite(values).all():
        raise ValueError(f'Expected {episodes} finite episode rewards, got {values.shape}: {path}')
    return values


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, default=Path.home() / 'ZSC-Eval')
    ap.add_argument('--repo', type=Path, default=Path.cwd())
    ap.add_argument('--smoke', action='store_true', help='2 episodes per test pair, separate output')
    ap.add_argument('--layout', choices=list(LAYOUTS), action='append', help='Optional subset of layouts')
    args = ap.parse_args()
    repo = args.repo.expanduser().resolve()
    source = args.source.expanduser().resolve()
    root = repo / 'E0_Environment_Setup_and_Baseline_Evaluation/PPO_SelfPlay'
    evaluator = repo / 'E0_Environment_Setup_and_Baseline_Evaluation/ZSC_Eval/scripts/eval_crossplay_v2.py'
    e0_protocol = repo / 'E0_Environment_Setup_and_Baseline_Evaluation/ZSC_Eval/results/evaluation/v2/evaluation_protocol_v2.json'
    if not (source / 'zsceval').is_dir():
        raise SystemExit(f'ZSC-Eval source not found: {source}')
    if not evaluator.is_file() or not e0_protocol.is_file():
        raise SystemExit('Missing E0 v2 evaluator or protocol. Run from the group repo root or specify --repo.')
    if not root.is_dir():
        raise SystemExit(f'Extract E0_PPO_SelfPlay first: {root}')
    observed = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if observed != COMMIT:
        raise SystemExit(f'Wrong ZSC-Eval commit: {observed}\nExpected: {COMMIT}. Use the pinned source checkout.')
    if subprocess.run(['git', '-C', str(source), 'diff', '--quiet', 'HEAD', '--', 'zsceval']).returncode:
        raise SystemExit('Tracked ZSC-Eval source is modified. Use a clean worktree at the expected commit.')
    e0 = json.loads(e0_protocol.read_text(encoding='utf-8'))
    eval_hash = sha(evaluator)
    expected_hash = e0['actual_patched_eval_script_sha256']
    if eval_hash != expected_hash:
        # Windows Git may convert LF to CRLF without changing Python semantics.
        normalized = hashlib.sha256(evaluator.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        if normalized != expected_hash:
            raise SystemExit(f'E0 evaluator checksum differs from E0 protocol: {eval_hash}\nExpected: {expected_hash}. Restore the original evaluator.')
    episodes = 2 if args.smoke else 100
    pairs = [(1, 1), (1, 2)] if args.smoke else list(itertools.product(SEEDS, repeat=2))
    layouts = list(LAYOUTS) if not args.layout else list(dict.fromkeys(args.layout))
    out = root / 'evaluation' / ('smoke' if args.smoke else 'stochastic_100')
    out.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(PYTHONPATH=str(source), POLICY_POOL='/', EVOLVE_ACTOR_POOL='/',
               WANDB_MODE='disabled', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MPLBACKEND='Agg')
    # Confirm imports are from the pinned source. E0 evaluated on CPU.
    check = ("import sys, torch, numpy, gym, zsceval, setproctitle, loguru; "
             "from pathlib import Path; "
             "print('Python', sys.version.split()[0], 'Torch', torch.__version__, 'NumPy', numpy.__version__, flush=True); "
             "print('ZSC-Eval:', zsceval.__file__, flush=True); "
             "assert Path(zsceval.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())")
    subprocess.run([sys.executable, '-c', check, str(source)], env=env, cwd=str(source), check=True)
    # Keep all policy files in their original form; only construct population YAMLs.
    hashes = {}
    for layout in LAYOUTS:
        population = {}
        hashes[layout] = {}
        for seed in SEEDS:
            folder = root / layout / f'seed{seed}'
            config = folder / 'policy_config.pkl'
            actor = folder / 'models' / ACTOR
            manifest = json.loads((folder / 'run_manifest.json').read_text(encoding='utf-8'))
            if (manifest['layout'], manifest['seed'], manifest['overcooked_version'],
                    manifest['observed_source_commit'], manifest['status'],
                    manifest['target_environment_steps']) != (layout, seed, 'old', COMMIT, 'success', 10_000_000):
                raise ValueError(f'Unexpected training provenance: {folder}')
            expected = [x['sha256'] for x in manifest['actor_checkpoints'] if Path(x['path']).name == ACTOR]
            actual = sha(actor)
            if expected != [actual]:
                raise ValueError(f'Actor hash mismatch: {actor}')
            hashes[layout][f'seed{seed}'] = {'actor_sha256': actual, 'policy_config_sha256': sha(config)}
            population[f'seed{seed}'] = {'policy_config_path': str(config), 'model_path': {'actor': str(actor)}, 'featurize_type': 'ppo'}
        layout_out = out / layout
        layout_out.mkdir(exist_ok=True)
        (layout_out / 'population_3seeds.yml').write_text(yaml.safe_dump(population, sort_keys=False), encoding='utf-8')

    protocol = {
        'source_commit': COMMIT, 'e0_evaluator_sha256': expected_hash,
        'driver_sha256': sha(Path(__file__).resolve()),
        'layouts': list(LAYOUTS), 'overcooked_version': 'old', 'mode': 'stochastic',
        'algorithm_name': 'population', 'algorithm_type': 'co-play', 'episode_length': 400,
        'episodes_per_pair': episodes, 'eval_seed': EVAL_SEED, 'n_eval_rollout_threads': 2,
        'device': 'cpu', 'ordered_pairs': [list(x) for x in pairs], 'smoke': args.smoke,
        'role_mapping': 'agent0 player0 / agent1 player1', 'checkpoint_hashes': hashes,
        'std': 'sample, ddof=1', 'bootstrap': 'percentile 95% CI, 10000 resamples'
    }
    protocol_path = out / 'evaluation_protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding='utf-8')) != protocol:
        raise SystemExit(f'Existing evaluation has different provenance: {out}. Move it aside before rerunning.')
    write_json(protocol_path, protocol)
    print(f'Preflight PASS | {len(layouts)} layouts x {len(pairs)} pairs x {episodes} episodes', flush=True)

    for layout in layouts:
        layout_out = out / layout
        for a, b in pairs:
            name = f'stochastic_seed{a}_seed{b}_n{episodes}'
            result = layout_out / f'{name}.json'
            reward_file = layout_out / f'{name}_episodes.json'
            log = layout_out / f'{name}.log'
            if reward_file.exists() and result.exists():
                try:
                    rewards = get_rewards(reward_file, a, b, episodes)
                    print(f'SKIP valid {layout} {a}x{b}: mean={rewards.mean():.2f}', flush=True)
                    continue
                except (ValueError, KeyError, TypeError, OSError):
                    pass
            result.unlink(missing_ok=True)
            reward_file.unlink(missing_ok=True)
            cmd = [sys.executable, '-u', str(evaluator),
                   '--algorithm_name', 'population', '--algorithm_type', 'co-play',
                   '--env_name', 'Overcooked', '--overcooked_version', 'old', '--layout_name', layout,
                   '--num_agents', '2', '--episode_length', '400',
                   '--population_yaml_path', str(layout_out / 'population_3seeds.yml'),
                   '--agent0_policy_name', f'seed{a}', '--agent1_policy_name', f'seed{b}',
                   '--n_rollout_threads', '2', '--n_eval_rollout_threads', '2', '--dummy_batch_size', '1',
                   '--eval_episodes', str(episodes), '--seed', str(EVAL_SEED),
                   '--experiment_name', f'Task9_{layout}_{name}', '--population_size', '3',
                   '--eval_result_path', str(result), '--use_wandb', '--cuda', '--eval_stochastic']
            (layout_out / f'{name}.command.txt').write_text(shlex.join(cmd) + '\n', encoding='utf-8')
            print(f'RUN {layout} | P0 seed{a} x P1 seed{b} | n={episodes} | log: {log.name}', flush=True)
            with log.open('w', encoding='utf-8') as f:
                rc = subprocess.run(cmd, cwd=str(source), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                # Do not allow a failed process to be mistaken for a completed pair.
                result.unlink(missing_ok=True)
                reward_file.unlink(missing_ok=True)
                raise RuntimeError(f'{layout} {a}x{b} failed ({rc}). Log: {log}\n' + log.read_text(errors='replace')[-5000:])
            if not result.is_file():
                raise RuntimeError(f'Missing result: {result}')
            rewards = get_rewards(reward_file, a, b, episodes)
            print(f'PASS {layout} {a}x{b}: {len(rewards)} rewards, mean={rewards.mean():.2f}', flush=True)

    # Rebuild summaries from all valid pairs (including completed earlier runs).
    episode_rows, summary_rows = [], []
    for li, layout in enumerate(LAYOUTS):
        layout_out = out / layout
        matrices = {a: {'player0_seed': a} for a in SEEDS}
        layout_count = 0
        for pi, (a, b) in enumerate(pairs):
            name = f'stochastic_seed{a}_seed{b}_n{episodes}'
            reward_file = layout_out / f'{name}_episodes.json'
            if not reward_file.is_file() or not (layout_out / f'{name}.json').is_file():
                continue
            rewards = get_rewards(reward_file, a, b, episodes)
            rng = np.random.default_rng(2026 + li * 9 + pi)
            draws = rng.choice(rewards, size=(10000, episodes), replace=True).mean(axis=1)
            lo, hi = np.quantile(draws, [.025, .975])
            mean = float(rewards.mean())
            base = {'layout': layout, 'layout_label': LAYOUTS[layout], 'mode': 'stochastic',
                    'seed_a': a, 'seed_b': b, 'pair_type': 'SP' if a == b else 'XP'}
            summary_rows.append(dict(base, n_episodes=episodes, mean=mean,
                                     std=float(rewards.std(ddof=1)), bootstrap_ci95_low=float(lo),
                                     bootstrap_ci95_high=float(hi), n_unique_rewards=int(np.unique(rewards).size)))
            episode_rows.extend(dict(base, episode=i, sparse_reward=float(x)) for i, x in enumerate(rewards, 1))
            matrices[a][f'player1_seed{b}'] = mean
            layout_count += 1
        if not args.smoke and layout_count == 9:
            write_csv(layout_out / 'crossplay_matrix.csv', list(matrices.values()))
    write_csv(out / 'episode_rewards.csv', episode_rows)
    write_csv(out / 'evaluation_summary.csv', summary_rows)
    target = len(LAYOUTS) * len(pairs)
    print(f'Completed {len(summary_rows)}/{target} pairs, {len(episode_rows)} episodes. Output: {out}', flush=True)
    if len(summary_rows) == target:
        print('SMOKE PASS' if args.smoke else 'FORMAL EVALUATION COMPLETE', flush=True)


if __name__ == '__main__':
    main()
