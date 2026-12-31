import unittest

from event_extractor import extract_events, extract_episode


class TestEvents(unittest.TestCase):
    def test_eight_steps(self):
        from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import (
            Action, Direction, OvercookedGridworld,
        )
        mdp = OvercookedGridworld.from_layout_name("random0")
        states = [mdp.get_standard_start_state()]
        u, d, l, r = Direction.NORTH, Direction.SOUTH, Direction.WEST, Direction.EAST
        s, i = Action.STAY, Action.INTERACT
        # P0 tries the empty counter, then P1 leaves an onion there.
        for joint in [(d, l), (l, i), (i, r), (i, i), (i, s), (u, s), (u, s), (i, s)]:
            states.append(mdp.get_state_transition(states[-1], joint)[0])
        self.assertEqual(list(extract_episode(states, mdp)), [
            (1, 1, "pickup_onion", "onion", (0, 2)),
            (3, 1, "put_on_counter", "onion", (2, 2)),
            (4, 0, "pickup_from_counter", "onion", (2, 2)),
            (4, 0, "handoff", "onion", (2, 2)),
            (7, 0, "put_onion_in_pot", "onion", (3, 0)),
        ])

    def test_shared_target(self):
        def state(left, right, obj=None):
            return dict(players=[
                dict(position=[1, 1], orientation=[1, 0], held_object=left),
                dict(position=[3, 1], orientation=[-1, 0], held_object=right),
            ], objects=[] if obj is None else [dict(obj, position=[2, 1])])

        onion = dict(name="onion")
        soup = dict(name="soup", state=["onion", 3, 20])
        for item in (onion, dict(name="dish"), soup):
            events = extract_events(state(item, None), state(None, item), ["", "  X"], 9)
            self.assertEqual(events, [
                (9, 0, "put_on_counter", item["name"], (2, 1)),
                (9, 1, "pickup_from_counter", item["name"], (2, 1)),
                (9, 1, "handoff", item["name"], (2, 1)),
            ])
        counter = ["", "  X"]
        placed = state(None, None, onion)
        left, right = state(onion, None), state(None, onion)
        for sequence in ([left, placed, left], [placed, right]):
            self.assertFalse(any(e.event == "handoff" for e in extract_episode(sequence, counter)))
        # Agent 1 takes the first onion and deposits it back, now as giver.
        rows = list(extract_episode([left, placed, placed, right, placed, left], counter))
        self.assertEqual([(e.t, e.agent) for e in rows if e.event == "handoff"], [(2, 1), (4, 0)])
        pot = ["", "  P"]
        empty = state(None, None)
        with self.assertRaises(ValueError):
            extract_events(state(onion, None), empty, pot, 0)
        two = dict(name="soup", state=["onion", 2, 0])
        rows = extract_events(state(onion, onion), state(None, None, two), pot, 0)
        self.assertEqual([e.agent for e in rows], [0, 1])
        before = state(None, None, dict(name="soup", state=["onion", 3, 19]))
        self.assertEqual(extract_events(before, state(None, None, soup), pot, 0), [])
        with self.assertRaises(ValueError):
            extract_events(dict(empty, timestep=4), dict(empty, timestep=6), pot)


if __name__ == "__main__":
    unittest.main()
