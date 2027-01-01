"""Run with ZSC-Eval f940869 on PYTHONPATH. No checkpoints required."""
import json
from collections import Counter, deque

from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import (
    Action, Direction, OvercookedGridworld,
)
from event_extractor import extract_events, extract_episode, NAMES


def run(name):
    mdp = OvercookedGridworld.from_layout_name(name)
    states = [mdp.get_standard_start_state()]
    infos = []

    def step(i, action):
        joint = [Action.STAY, Action.STAY]
        joint[i] = action
        state, info = mdp.get_state_transition(states[-1], tuple(joint))
        states.append(state)
        infos.append(info)

    def use(i, target):
        # Walk to the station while the other player stays still.
        players = states[-1].players
        todo = deque([(players[i].position, [])])
        seen = {players[1-i].position, players[i].position}
        while todo:
            pos, path = todo.popleft()
            for d in Direction.ALL_DIRECTIONS:
                nxt = Action.move_in_direction(pos, d)
                if nxt == target:
                    for move in path + [d, Action.INTERACT]:
                        step(i, move)
                    return
                if nxt not in seen and mdp.get_terrain_type_at_pos(nxt) == " ":
                    seen.add(nxt)
                    todo.append((nxt, path + [d]))
        raise ValueError(target)

    chef, onion, dish, pot, serve = {
        "random0": (0, (0, 2), (0, 3), (3, 0), (3, 4)),
        "random1": (1, (0, 3), (0, 2), (4, 1), (2, 4)),
        "unident_s": (0, (5, 1), (5, 4), (4, 2), (8, 1)),
    }[name]

    def fetch(target):
        if name == "random0":
            use(1, target)
            use(1, (2, 2))
            use(0, (2, 2))
        else:
            use(chef, target)

    for _ in range(5):
        for _ in range(3):
            fetch(onion)
            use(chef, pot)
        fetch(dish)
        while states[-1].objects[pot].state[2] < mdp.soup_cooking_time:
            step(chef, Action.STAY)
        use(chef, pot)
        use(chef, serve)
    while len(infos) < 400:
        step(0, Action.STAY)
    assert len(infos) == 400
    rows = list(extract_episode(states, mdp))
    assert rows == list(extract_episode(states, mdp))
    saved = json.loads(json.dumps([s.to_dict() for s in states]))
    assert rows == list(extract_episode(saved, mdp.terrain_mtx))
    pending = {}
    online = []
    for t, info in enumerate(infos):
        events = extract_events(states[t], states[t+1], mdp, pending=pending)
        online.extend(events)
        for i, counters in enumerate(info["shaped_info_by_agent"]):
            expected = Counter((NAMES[k], k.split("_")[1] if k.endswith("_X") else None)
                               for k in NAMES if k != "handoff" for _ in range(counters[k]))
            actual = Counter((e.event, e.object if e.event.endswith("counter") else None)
                             for e in events if e.agent == i and e.event != "handoff")
            assert expected == actual, (name, t, i, expected, actual)
    assert online == rows
    transfers = [e for e in rows if e.event == "handoff"]
    assert [e.object for e in transfers] == (["onion"] * 3 + ["dish"]) * (5 if name == "random0" else 0)
    assert all(e.agent == 0 and e.location == (2, 2) for e in transfers)
    reward = sum(sum(info["sparse_reward_by_agent"]) for info in infos)
    counts = Counter(e.event for e in rows)
    assert counts["deliver_soup"] == reward / 20 == 5
    assert counts["put_onion_in_pot"] == 15
    print(name, len(infos), len(rows), len(transfers), counts["put_onion_in_pot"], counts["deliver_soup"], reward)
    return rows


if __name__ == "__main__":
    print("layout steps events handoffs placements deliveries sparse")
    for layout in ("random0", "random1", "unident_s"):
        rows = run(layout)
        if layout == "random0":
            import csv
            with open("random0_events.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(rows[0]._fields)
                writer.writerows(rows)
