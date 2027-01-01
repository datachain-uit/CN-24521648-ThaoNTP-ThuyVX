"""Audit archived Kaggle output with the standard library, without running policies."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O")
    versions = json.loads((RESULTS / "versions.json").read_text())
    for path, digest in versions["hashes"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    status = json.loads((RESULTS / "status.json").read_text())
    assert status["status"] == "PASS" and status["stage"] == "complete"
    assert "OK" in (RESULTS / "unit_tests/run.log").read_text().splitlines()
    scripted = (RESULTS / "scripted/run.log").read_text().splitlines()
    assert scripted[1:] == ["random0 400 105 20 15 5 100", "random1 400 45 0 15 5 100",
                            "unident_s 400 45 0 15 5 100"]
    base = RESULTS / "mappo/self_play"
    with (base / "summary.csv").open() as f:
        runs = list(csv.DictReader(f))
    expected = {(layout, str(seed), str(ep)) for layout in ("random0", "random1", "unident_s")
                for seed in (1, 2, 3) for ep in range(versions["episodes_per_seed"])}
    assert len(runs) == status["episodes"] == len(expected)
    totals = Counter()
    for r in runs:
        layout, seed, ep = r["layout"], r["seed"], r["episode"]
        expected.remove((layout, seed, ep))
        folder = base / layout / ("seed" + seed)
        with (folder / f"events_{ep}.csv").open() as f:
            events = list(csv.DictReader(f))
        with gzip.open(folder / f"trajectory_{ep}.json.gz", "rt") as f:
            trace = json.load(f)
        assert r["status"] == "PASS" and len(events) == int(r["events"])
        assert len(trace["states"]) == 401 and len(trace["steps"]) == int(r["steps"]) == 400
        assert [s["timestep"] for s in trace["states"]] == list(range(401))
        pending, delivered, handoffs = {}, Counter(), 0
        last = -1
        for n, row in enumerate(events):
            t, agent = int(row["t"]), int(row["agent"])
            assert last <= t < 400 and agent in (0, 1)
            last = t
            pos = row["location"]
            if row["event"] == "put_on_counter":
                assert pos not in pending
                pending[pos] = row
            elif row["event"] == "pickup_from_counter":
                prev = pending.pop(pos)
                assert prev["object"] == row["object"]
                if prev["agent"] != row["agent"]:
                    assert events[n+1] == dict(row, event="handoff")
                    handoffs += 1
            elif row["event"] == "deliver_soup":
                delivered[t] += 1
        for t, step in enumerate(trace["steps"]):
            assert step["sparse"] == 20 * delivered[t], (folder, t)
        count = Counter(row["event"] for row in events)
        assert count["handoff"] == handoffs == int(r["handoffs"])
        assert count["deliver_soup"] == int(r["deliveries"]) == int(r["sparse"]) / 20
        assert count["put_onion_in_pot"] == int(r["pot_events"]) == int(r["pot_counter"])
        totals.update(count)
    print("PASS", len(runs), "self-play episodes", dict(totals))


if __name__ == "__main__":
    verify()
