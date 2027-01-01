#!/usr/bin/env python3
"""Plot sparse AND shaped reward: 3 seeds + mean +/- sample std.

Run on Windows/JupyterLab using the local repository with TensorBoard logs.
Requires: numpy, pandas, matplotlib, tensorboard.
Never silently invent missing shaped reward data.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def load_seed(log_dir: Path, metric: str):
    files = sorted(log_dir.rglob("events.out.tfevents.*"))
    if not files:
        raise FileNotFoundError(f"No TensorBoard event files under {log_dir}")
    by_step = {}
    all_tags = set()
    matched_files = []
    for file in files:
        try:
            acc = EventAccumulator(str(file), size_guidance={"scalars": 0})
            acc.Reload()
            tags = acc.Tags().get("scalars", [])
        except Exception as ex:
            warnings.warn(f"Could not read {file}: {ex}")
            continue
        all_tags.update(tags)
        # Avoid accidental inclusion of eval_ep_sparse_r or by_agent metrics.
        choices = [tag for tag in tags if tag.split("/")[-1] == f"ep_{metric}_r"
                   and "eval" not in tag.lower()]
        if not choices:
            continue
        if len(choices) > 1:
            print(f"WARNING multiple matching tags in {file}: {choices}")
        for tag in choices:
            for item in acc.Scalars(tag):
                # For duplicate steps from multiple files, latest wall time wins.
                prev = by_step.get(item.step)
                if prev is None or item.wall_time >= prev[0]:
                    by_step[item.step] = (item.wall_time, float(item.value))
        matched_files.append(str(file))
    if len(by_step) < 2:
        raise RuntimeError(
            f"Missing ep_{metric}_r training series under {log_dir}. "
            f"Available tags: {sorted(all_tags)[:100]}"
        )
    x = np.array(sorted(by_step), dtype=float)
    y = np.array([by_step[t][1] for t in x], dtype=float)
    if not np.isfinite(y).all():
        raise RuntimeError(f"Non-finite reward series in {log_dir}")
    return x, y, matched_files


def run(root: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    curves = {}
    provenance = {}
    for metric in ("sparse", "shaped"):
        curves[metric] = {}
        for seed in (1, 2, 3):
            log_dir = root / "results" / f"seed{seed}" / "tensorboard_logs"
            x, y, src = load_seed(log_dir, metric)
            curves[metric][seed] = (x, y)
            provenance[f"seed{seed}_{metric}"] = {
                "n_observed_points": len(x),
                "min_step": int(x.min()), "max_step": int(x.max()),
                "source_event_files": src,
            }
            print(f"{metric} seed {seed}: {len(x)} points, {int(x.min())}..{int(x.max())}")

    # Common overlapping range. Interpolate only *within* observed bounds.
    six = [curves[m][s][0] for m in ("sparse", "shaped") for s in (1, 2, 3)]
    xmin = max(float(x.min()) for x in six)
    xmax = min(float(x.max()) for x in six)
    if xmax <= xmin:
        raise RuntimeError("The six reward traces have no overlapping x range")
    grid = sorted({float(v) for arr in six for v in arr if xmin <= v <= xmax})
    if len(grid) < 2:
        raise RuntimeError("Insufficient common steps to plot")
    steps = np.array(grid)
    aggregate = {"env_steps": steps.astype(int)}
    interpolated = {}
    for metric in ("sparse", "shaped"):
        arrays = []
        for seed in (1, 2, 3):
            x, y = curves[metric][seed]
            values = np.interp(steps, x, y)
            aggregate[f"{metric}_seed{seed}"] = values
            arrays.append(values)
        mat = np.vstack(arrays)
        aggregate[f"{metric}_mean"] = mat.mean(axis=0)
        aggregate[f"{metric}_std"] = mat.std(axis=0, ddof=1)
        interpolated[metric] = mat
    pd.DataFrame(aggregate).to_csv(out / "learning_curve_mean_std.csv", index=False)
    provenance["alignment"] = {
        "method": "linear_interpolation_on_union_of_logged_steps_within_all_six_series_overlap",
        "xmin": int(xmin), "xmax": int(xmax),
        "n_grid_steps": len(steps), "std_definition": "sample_std_across_3_seeds_ddof_1",
    }
    (out / "learning_curve_sources.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")

    # Also export distinct standalone figures for sparse and shaped rewards,
    # so each requested metric has an independently citable figure.
    for metric, name in (("sparse", "Sparse reward"), ("shaped", "Shaped reward")):
        fig_single, ax_single = plt.subplots(figsize=(10, 5.6))
        xx = steps / 1e6
        for seed in (1, 2, 3):
            ax_single.plot(xx, aggregate[f"{metric}_seed{seed}"],
                           alpha=0.55, linewidth=1.2, label=f"Seed {seed}")
        mean = aggregate[f"{metric}_mean"]
        std = aggregate[f"{metric}_std"]
        ax_single.plot(xx, mean, linewidth=2.2, color="black", label="Mean (3 seeds)")
        ax_single.fill_between(xx, mean - std, mean + std,
                               alpha=0.2, color="gray", label="Mean ± std")
        ax_single.set(xlabel="Environment steps (millions)",
                      ylabel="Episodic reward", title=f"E0 — {name}, 3 seeds")
        ax_single.grid(alpha=0.2)
        ax_single.legend(loc="best")
        fig_single.tight_layout()
        single_path = out / f"learning_curve_{metric}_mean_std.png"
        fig_single.savefig(single_path, dpi=180)
        plt.close(fig_single)
        print("Saved:", single_path)

    fig, axes = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    for ax, metric, name in zip(axes, ("sparse", "shaped"), ("Sparse reward", "Shaped reward")):
        xx = steps / 1e6
        for seed in (1, 2, 3):
            ax.plot(xx, aggregate[f"{metric}_seed{seed}"],
                    alpha=0.45, linewidth=1, label=f"Seed {seed}")
        mean = aggregate[f"{metric}_mean"]
        std = aggregate[f"{metric}_std"]
        ax.plot(xx, mean, linewidth=2.2, label="Mean (3 seeds)", color="black")
        ax.fill_between(xx, mean - std, mean + std, alpha=0.2, color="gray", label="Mean ± std")
        ax.set_title(name)
        ax.set_ylabel("Episodic reward")
        ax.grid(alpha=0.2)
        ax.legend(loc="best")
    axes[-1].set_xlabel("Environment steps (millions)")
    fig.suptitle("E0 — MAPPO SP, Cramped Room, 3 seeds")
    fig.tight_layout()
    outpath = out / "learning_curve_mean_std.png"
    fig.savefig(outpath, dpi=180)
    plt.close(fig)
    print("Saved:", outpath)
    print("Important: alignment uses interpolation, documented in learning_curve_sources.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--e0-root", type=Path, required=True,
                   help="Local path to CN-.../E0_Environment_Setup_and_Baseline_Evaluation/ZSC_Eval directory")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    run(a.e0_root, a.out or a.e0_root / "results" / "evaluation")
