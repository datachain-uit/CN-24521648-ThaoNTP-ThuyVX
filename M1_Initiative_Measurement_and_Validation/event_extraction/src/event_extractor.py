"""State-only extraction for two-player onion layouts in ZSC-Eval old."""
from collections.abc import Mapping
from typing import NamedTuple, Tuple


class Event(NamedTuple):
    t: int
    agent: int
    event: str
    object: str
    location: Tuple[int, int]


# M0 §1.1. Handoff is derived from two counter events.
NAMES = {
    "handoff": "handoff",
    "pickup_onion_from_O": "pickup_onion",
    "pickup_dish_from_D": "pickup_dish",
    "PLACEMENT_IN_POT": "put_onion_in_pot",
    "SOUP_PICKUP": "pickup_soup",
    "delivery": "deliver_soup",
    **{f"put_{obj}_on_X": "put_on_counter" for obj in ("dish", "onion", "soup")},
    **{f"pickup_{obj}_from_X": "pickup_from_counter" for obj in ("dish", "onion", "soup")},
}


def _snapshot(state):
    data = state if isinstance(state, Mapping) else state.to_dict()
    if len(data["players"]) != 2:
        raise ValueError("Expected two players")
    objects = data["objects"]
    if isinstance(objects, Mapping):
        objects = objects.values()
    board = {tuple(o["position"]): _item(o) for o in objects}
    return data, board


def _item(obj):
    if obj is None:
        return None
    if obj["name"] == "soup":
        kind, count, ticks = obj["state"]
        if kind != "onion":
            raise ValueError("Expected onion soup")
        return ("soup", count, ticks)
    if obj["name"] not in ("onion", "dish"):
        raise ValueError("Unsupported ingredient")
    return (obj["name"],)


def extract_events(state, next_state, layout, t=None, *, names=NAMES, pending=None):
    """Return events in engine order. layout is an old MDP or rows indexed [y][x]."""
    a, board = _snapshot(state)
    b, final = _snapshot(next_state)
    if t is None:
        t = a.get("timestep")
    if t is None or a.get("timestep", t) != t or b.get("timestep", t + 1) != t + 1:
        raise ValueError("Expected consecutive states and transition start time")
    capacity = getattr(layout, "num_items_for_soup", 3)
    cook = getattr(layout, "soup_cooking_time", 20)
    orders = a.get("order_list")
    events = []
    # Simulate only confirmed hand changes. P0 can modify P1's target.
    for i, (p, q) in enumerate(zip(a["players"], b["players"])):
        old, new = _item(p["held_object"]), _item(q["held_object"])
        if old == new:
            continue
        x, y = map(int, p["position"])
        dx, dy = map(int, p["orientation"])
        pos = (x + dx, y + dy)
        tile = (layout.get_terrain_type_at_pos(pos) if hasattr(layout, "get_terrain_type_at_pos")
                else layout[pos[1]][pos[0]])
        cell = board.get(pos)
        if tuple(p["position"]) != tuple(q["position"]) or tuple(p["orientation"]) != tuple(q["orientation"]):
            raise ValueError(f"Movement during interaction at {t}, player {i}")
        if old is None and (tile, new) in (("O", ("onion",)), ("D", ("dish",))):
            key, obj = f"pickup_{new[0]}_from_{tile}", new[0]
        elif tile == "X" and old and new is None and cell is None:
            board[pos] = old
            key, obj = f"put_{old[0]}_on_X", old[0]
        elif tile == "X" and old is None and new == cell:
            del board[pos]
            key, obj = f"pickup_{new[0]}_from_X", new[0]
        elif tile == "P" and old == ("onion",) and new is None:
            count = cell[1] if cell else 0
            if count >= capacity:
                raise ValueError(f"Full pot at {pos}")
            board[pos] = ("soup", count + 1, 0)
            key, obj = "PLACEMENT_IN_POT", "onion"
        elif (tile == "P" and old == ("dish",) and new and new == cell
              and cell[0] == "soup" and cell[1] == capacity and cell[2] >= cook):
            del board[pos]
            key, obj = "SOUP_PICKUP", "soup"
        elif tile == "S" and old and old[0] == "soup" and new is None:
            if old[1] != capacity or old[2] < cook:
                raise ValueError("Invalid served soup")
            if orders is not None:
                if not orders:
                    raise ValueError("Episode already terminal")
                if orders[0] not in ("onion", "any"):
                    continue
                orders = orders[1:]
            key, obj = "delivery", "soup"
        else:
            raise ValueError(f"Inconsistent hand change at {t}, player {i}, {pos}")
        events.append(Event(int(t), i, names[key], obj, pos))

    # Cooking advances automatically, without a player event.
    def contents(items):
        return {pos: item[:2] for pos, item in items.items()}

    if contents(board) != contents(final) or orders != b.get("order_list"):
        raise ValueError(f"Inconsistent board or orders at transition {t}")
    # Update history only after validating the entire transition.
    # One object per counter, no autonomous counter changes in old.
    if pending is None:
        pending = {}
    rows = []
    for e in events:
        rows.append(e)
        if e.event == names[f"put_{e.object}_on_X"]:
            pending[e.location] = e
        elif e.event == names[f"pickup_{e.object}_from_X"]:
            placed = pending.pop(e.location, None)
            if placed and placed.agent != e.agent and placed.object == e.object:
                rows.append(e._replace(event=names["handoff"]))
    return rows


def extract_episode(states, layout, start=0, *, names=NAMES):
    """Yield rows for one episode including its terminal observation."""
    pending = {}
    it = iter(states)
    prev = next(it, None)
    for t, current in enumerate(it, start):
        yield from extract_events(prev, current, layout, t, names=names, pending=pending)
        prev = current
