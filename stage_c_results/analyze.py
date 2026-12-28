"""Read-only Stage C audit and matched performance analysis."""
from collections import defaultdict, Counter
from statistics import geometric_mean, median
import csv

import numpy as np
from scipy.linalg import subspace_angles

from phase3_confirm import broker as c
HERE = c.Path(__file__).resolve().parent
PIN = "c467e0686a7e37cd4f3993b574e6528139633b72dcbd40725f3175a74f80e753"
CLOCKS = ("solver_seconds", "total_seconds", "valid_seconds")
METRICS = ("residual", "backward", "orthogonality", "eigenvalue", "subspace")


def save(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit():
    reg = c.registration()
    assert c.digest(c.ROOT / "registration.json") == PIN == c.digest(c.HERE / "registration.json")
    assert reg == c.read(c.ROOT / "registration.json")
    assert sorted(x.name for x in c.ROOT.glob("batch-*")) == [f"batch-{i:03}" for i in range(48)]
    records, calls = [], []
    previous = None
    for i, batch in enumerate(reg["jobs"]):
        folder = c.ROOT / f"batch-{i:03}"
        assert not c.reserve(folder)
        key = (batch["n"], tuple(batch["gaps"]), batch["seed"])
        if key != previous:
            data = c.fixture(*key, orientation=batch["orientation"])
            previous = key
            print("Auditing", key, flush=True)
        a, _, d, u = data
        assert c.read(folder / "reservation.json") == dict(batch=batch, inputs=c.hashes(data), registration=PIN)
        result = c.read(folder / "result.json")
        c.compare(result, c.check(folder, batch, data, reg))
        records.append(result)
        for r, t in zip(result["rows"], c.lines(folder / "screen.jsonl")):
            file = folder / (r["id"] + ".npz")
            with np.load(file, allow_pickle=False) as z:
                x, e = z["vectors"], z["values"]
            rho = np.linalg.norm(a @ x - x * e, axis=0)
            values = [max(rho), max(rho / ((2 + abs(e)) * np.linalg.norm(x, axis=0))),
                      np.linalg.norm(x.T @ x - np.eye(8), "fro"), max(abs(np.sort(e) - d[:8])),
                      max(np.sin(subspace_angles(u, x)))]
            for k, v in zip(METRICS, values):
                np.testing.assert_allclose(r[k], v, atol=5e-15, rtol=1e-7)
            assert r["valid"] and r["native_count"] >= 8 and r["solver_seconds"] > 0
            assert values[0] <= 1e-7 and values[2] <= 1e-8 and values[3] <= 1e-5
            if batch["mode"] == "M3d":
                assert t["reason"] == "gap"
                assert [step for step, h, g in t["history"] if max(g) >= max(h)] == [t["switch"]]
            if batch["mode"] == "F17":
                assert t["switch"] == 17 and t["reason"] == "fixed"
            calls.append(dict(batch=i, n=key[0], g8=key[1][0], g13=key[1][1], seed=key[2],
                              orientation=batch["orientation"], mode=batch["mode"], **r,
                              mixed_s=t.get("mixed_s", 0), high_s=t.get("high_s", 0),
                              repair_s=t.get("repair_s", 0), export_sha256=c.digest(file),
                              manifest_sha256=c.digest(folder / "manifest.json")))
    assert c.summarize(records) == c.read(c.ROOT / "confirmation.json")
    save("calls.csv", calls)
    print("max metrics", {k: max(r[k] for r in calls) for k in METRICS})
    print("native counts", Counter(r["native_count"] for r in calls))
    return calls


def analyze(calls):
    groups = defaultdict(list)
    for r in calls:
        if not r["warmup"]:
            groups[r["batch"]].append(r)
    cells = defaultdict(dict)
    rows = []
    endpoints = (*CLOCKS, "iterations", "steps_mixed", "steps64", "checks", "mixed_s", "high_s", "repair_s",
                 "peak_allocated_bytes", *METRICS)
    for batch, reps in groups.items():
        assert len(reps) == 3 and all(r["valid"] for r in reps)
        meta = {k: reps[0][k] for k in ("n", "g8", "g13", "seed", "mode")}
        key = tuple(meta[k] for k in ("n", "g8", "g13", "seed"))
        values = [r["valid_seconds"] for r in reps]
        row = dict(batch=batch, **meta, **{k: median(r[k] for r in reps) for k in endpoints},
                   valid_min=min(values), valid_max=max(values), dispersion=(max(values)-min(values))/median(values))
        cells[key][meta["mode"]] = row
        rows.append(row)
    for cell in cells.values():
        for row in cell.values():
            for k in CLOCKS:
                row["speed_" + k] = cell["M0"][k] / row[k]
    save("cells.csv", rows)
    scores = []
    for n in (0, 2048, 4096):
        selected = [cell for key, cell in cells.items() if n in (0, key[0])]
        for m in c.MODES:
            r = dict(n=n, mode=m, matched=len(selected))
            for k in CLOCKS:
                r[k] = geometric_mean(cell[m]["speed_" + k] for cell in selected)
            scores.append(r)
            subset = [cell[m] for cell in selected]
            print(r, "medians", {k: round(median(x[k] for x in subset), 6) for k in
                  (*CLOCKS, "mixed_s", "repair_s", "high_s", "steps_mixed", "steps64", "checks", "dispersion")},
                  "valid speed range", min(x["speed_valid_seconds"] for x in subset),
                  max(x["speed_valid_seconds"] for x in subset))
    save("speedups.csv", scores)
    print("F17 faster", sum(x["F17"]["valid_seconds"] < x["M3d"]["valid_seconds"] for x in cells.values()))
    print("F17/M3d overlapping range", sum(max(x[m]["valid_min"] for m in ("F17","M3d")) <=
          min(x[m]["valid_max"] for m in ("F17","M3d")) for x in cells.values()))


if __name__ == "__main__":
    analyze(audit())
