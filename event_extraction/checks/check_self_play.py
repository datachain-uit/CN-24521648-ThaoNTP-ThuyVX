"""Stochastic MAPPO self-play for extraction checks only."""
import ast
import csv
import gzip
import hashlib
import json
import os
import pickle
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from zsceval.algorithms.r_mappo.algorithm.r_actor_critic import R_Actor
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import (
    Action, Direction, OvercookedGridworld,
)
from event_extractor import Event, NAMES, extract_episode, extract_events

torch.set_num_threads(1)
root = Path(os.environ["CHECKPOINTS"])
out = Path("self_play")
out.mkdir(exist_ok=True)
# Reuse the pinned wrapper's exact mask without importing its visualization stack.
source = Path(os.environ["ZSC"]) / "zsceval/envs/overcooked/Overcooked_Env.py"
method, = [node for node in ast.walk(ast.parse(source.read_text()))
           if isinstance(node, ast.FunctionDef) and node.name == "_get_available_actions"]
exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"))


def verified(folder, group, file):
    manifest = json.loads((folder / "run_manifest.json").read_text())
    path = folder / file
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not any(Path(x["path"]).name == path.name and x["sha256"] == digest for x in manifest[group]):
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def key(e):
    if e.event == "put_on_counter":
        return f"put_{e.object}_on_X"
    if e.event == "pickup_from_counter":
        return f"pickup_{e.object}_from_X"
    return next(k for k, v in NAMES.items() if v == e.event)


@torch.inference_mode()
def run(layout, seed, writer):
    folder = root / layout / f"seed{seed}"
    config = verified(folder, "policy_configs", "policy_config.pkl")
    weights = verified(folder, "actor_checkpoints", "models/actor_periodic_10000000.pt")
    with config.open("rb") as f:
        args, obs_space, _, act_space = pickle.load(f)
    actor = R_Actor(args, obs_space, act_space)
    actor.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    actor.eval()
    mdp = OvercookedGridworld.from_layout_name(layout)
    wrapper = SimpleNamespace(num_agents=2, base_mdp=mdp, base_env=SimpleNamespace(),
                              use_available_actions=getattr(args, "use_available_actions", True))
    dest = out / layout / f"seed{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    for ep in range(int(os.environ["EPISODES"])):
        torch.manual_seed(2026 + ep)
        states = [mdp.get_standard_start_state()]
        h = torch.zeros(2, args.recurrent_N, args.hidden_size)
        masks = torch.zeros(2, 1)
        pending, events, trace = {}, [], []
        reward = placements = 0
        for t in range(400):
            state = states[-1]
            wrapper.base_env.state = state
            obs = np.asarray(mdp.lossless_state_encoding(
                state, add_timestep=args.use_timestep_feature, horizon=400,
                add_identity=args.use_identity_feature), dtype=np.float32) * 255
            assert obs.shape[1:] == tuple(obs_space.shape), obs.shape
            actions, _, h = actor(obs, h, masks, _get_available_actions(wrapper), deterministic=False)
            masks.fill_(1)
            ids = actions.flatten().tolist()
            nxt, info = mdp.get_state_transition(state, tuple(Action.INDEX_TO_ACTION[i] for i in ids))
            states.append(nxt)
            rows = extract_events(state, nxt, mdp, pending=pending)
            events.extend(rows)
            for i, stats in enumerate(info["shaped_info_by_agent"]):
                actual = Counter(key(e) for e in rows if e.agent == i and e.event != "handoff")
                expected = Counter({k: stats[k] for k in NAMES if k != "handoff" and stats[k]})
                assert actual == expected, (layout, seed, ep, t, i, actual, expected)
                placements += stats["PLACEMENT_IN_POT"]
            sparse = int(sum(info["sparse_reward_by_agent"]))
            reward += sparse
            trace.append(dict(actions=ids, sparse=sparse))
        assert events == list(extract_episode(states, mdp))
        counts = Counter(e.event for e in events)
        assert counts["deliver_soup"] * 20 == reward
        assert counts["put_onion_in_pot"] == placements
        with (dest / f"events_{ep}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(Event._fields)
            w.writerows(events)
        with gzip.open(dest / f"trajectory_{ep}.json.gz", "wt") as f:
            json.dump(dict(states=[s.to_dict() for s in states], steps=trace), f, default=int)
        writer.writerow([layout, seed, ep, 400, len(events), counts["handoff"],
                         counts["put_onion_in_pot"], placements, counts["deliver_soup"], reward, "PASS"])
        print(layout, seed, ep, "sparse", reward, "events", len(events), flush=True)


if __name__ == "__main__":
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("layout seed episode steps events handoffs pot_events pot_counter deliveries sparse status".split())
        for layout in ("random0", "random1", "unident_s"):
            for seed in (1, 2, 3):
                run(layout, seed, w)
