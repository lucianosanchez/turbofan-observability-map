"""Verify the paper's main counts from reports/ or a full results/ directory.

No model is fitted. The main p-values are on the 0.001 permutation grid,
so the four decimal places in TEST.md retain their full precision.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def require(condition, label):
    if not condition:
        raise ValueError(f"Mismatch with the manuscript: {label}")


def bh(p, size=None):
    ranked = sorted((value, pair) for pair, value in p.items())
    size = size or len(ranked)
    k = max((i for i, (v, _) in enumerate(ranked, 1) if v <= .05 * i / size), default=0)
    return {key for _, key in ranked[:k]}


def check(root):
    obs = json.loads((root / "obs/TEST.json").read_text())
    rob = json.loads((root / "rob/TEST.json").read_text())
    require(obs["E1"]["pooled"] == [2, 88], "E1")
    for record, key, expected in [(obs, "E2", (36, 44)), (rob, "R1", (0, 88)),
                                  (rob, "R2", (39, 44))]:
        require((record[key]["rejected"], record[key]["n"]) == expected, key)
    rows = [list(map(str.strip, line.strip("|").split("|")))
            for line in (root / "obs/TEST.md").read_text().splitlines()
            if line.startswith(("| DS", "| FD"))]
    p = {(a, b): float(v) for a, b, v, *_ in rows if v != "--"}
    hits = bh(p)
    require((len(rows), len(p), len(hits)) == (104, 28, 18), "BH counts")
    require(hits == set(map(tuple, obs["rules"]["rejected"])) ==
            {(r[0], r[1]) for r in rows if r[-1] == "*"}, "BH identities")
    require(len(bh(p, 104)) == 15, "sensitivity with 104 hypotheses")
    print("Main map: 18/28 passing BH, 15/104 with untested p-values set to one.")
    for key, n, overlap in [("direct", 24, 13), ("corrected", 27, 13),
                            ("D05", 20, 17), ("D2", 20, 18)]:
        other = {(a, b) for a, b, *_ in rob[key]}
        require((len(other), len(hits & other)) == (n, overlap), key)
        print(f"{key}: {n} detections, {overlap} pairs shared with the main map.")
    keys = sorted(p)
    raw = {(f.stem.split("_")[0], sig): values
           for f in (root / "calibration/raw").glob("*_500.json")
           for sig, values in json.loads(f.read_text()).items()}
    require(set(raw) == set(p), "fixed rules")
    for scenario, expected, rates in [("independent", 19, (4.74, 5.01)),
                                      ("flight", 145, (5.26, 15.02))]:
        matrix = np.array([raw[key][scenario] for key in keys], float).T
        require(matrix.shape == (500, 28) and np.all((matrix > 0) & (matrix <= 1)),
                scenario)
        count = sum(bool(bh(dict(zip(keys, row)))) for row in matrix)
        require(count == expected, scenario + " BH")
        for bank, rate in zip(["FD", "DS"], rates):
            use = [a.startswith(bank) for a, _ in keys]
            require(round(100 * (matrix[:, use] < .05).mean(), 2) == rate, scenario + bank)
        print(f"{scenario}: {count}/500 fleets with at least one BH detection.")
        if scenario == "flight":
            below = {k: int((matrix[:, keys.index(k)] <= p[k]).sum()) for k in hits}
            require(below["DS04", "T30"] == 8, "DS04 T30")
            require({k for k in hits if below[k] >= 25} ==
                    {("DS04", "T24"), ("DS08a", "T24")}, "structured-null flags")
    if (root / "obs/test").exists():
        for seed in range(3):
            values = {}
            for subset in {row[0] for row in rows}:
                f = root / "obs/test" / f"{subset}__seed{seed}.json"
                for r in json.loads(f.read_text())["validation"]:
                    if r.get("p") is not None and np.isfinite(r["p"]):
                        values[subset, r["signal"]] = r["p"]
            require(hits <= bh(values), f"main-pair persistence for seed {seed}")
        print("Checked all three permutation seeds from individual files.")
    else:
        print("Summary archive only. Individual seed files were not checked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("reports"))
    check(parser.parse_args().directory)
