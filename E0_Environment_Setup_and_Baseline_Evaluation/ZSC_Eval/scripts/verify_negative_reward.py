#!/usr/bin/env python3
"""Replay the E0 Random x Random MDP baseline and trace negative sparse rewards.
Use the SAME Kaggle Python 3.9 micromamba environment as the original random baseline.
This is a diagnostic verification; it does not retrain anything.
"""
from pathlib import Path
import csv
import json
import numpy as np
from zsceval.envs.overcooked_new.src.overcooked_ai_py.mdp.actions import Action
from zsceval.envs.overcooked_new.src.overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

OUT = Path('/kaggle/working/E0_evaluation_v2')
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)
mdp = OvercookedGridworld.from_layout_name('cramped_room', start_order_list=None)
assert mdp.num_players == 2 and len(Action.ALL_ACTIONS) == 6
negative_steps = []
episode_rewards = []
for episode in range(1, 51):
    state = mdp.get_standard_start_state()
    ep_total = 0.0
    for step in range(1, 401):
        actions = [Action.INDEX_TO_ACTION[int(rng.integers(0, 6))] for _ in range(2)]
        previous = state
        state, info = mdp.get_state_transition(
            state, tuple(actions), display_phi=False, motion_planner=None
        )
        rewards = list(map(float, info['sparse_reward_by_agent']))
        ep_total += sum(rewards)
        for player_idx, value in enumerate(rewards):
            if value < 0:
                p = previous.players[player_idx]
                held = p.get_object() if p.has_object() else None
                soup_ingredients = None
                if held is not None and held.name == 'soup':
                    soup_ingredients = [str(i) for i in held.ingredients]
                negative_steps.append({
                    'episode': episode, 'step': step, 'player': player_idx,
                    'negative_sparse_reward': value,
                    'action': str(actions[player_idx]),
                    'held_object': str(getattr(held, 'name', None)),
                    'held_soup_ingredients': str(soup_ingredients),
                    'all_orders': str(previous.all_orders),
                })
        if mdp.is_terminal(state):
            break
    episode_rewards.append(ep_total)

print('Random x Random 50eps mean=',round(np.mean(episode_rewards),3),
      'std=',round(np.std(episode_rewards,ddof=1),3),
      'min=',np.min(episode_rewards),'max=',np.max(episode_rewards))
print('Negative step count=', len(negative_steps))
print('Expected previous baseline ~mean=-0.8, std=2.74, min=-10, max=0.')
if negative_steps:
    with (OUT/'random_negative_reward_trace.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(negative_steps[0]))
        writer.writeheader();writer.writerows(negative_steps)
    print('Example:',negative_steps[0])
else:
    print('No negative step observed in this replay; check config and original random baseline source.')
(OUT/'random_reward_replay.json').write_text(json.dumps({
    'seed':2026,'episodes':50,'horizon':400,
    'all_episode_rewards':episode_rewards,
    'negative_step_count':len(negative_steps),
    'rule_source':'overcooked_new/src/overcooked_ai_py/mdp/overcooked_mdp.py get_recipe_value: -10 for invalid order',
},indent=2),encoding='utf-8')
