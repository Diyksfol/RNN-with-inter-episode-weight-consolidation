"""Reproduce the six-set screen, with a sensitivity check around the threshold."""
import csv
import json
import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FORMULAS = runpy.run_path(str(ROOT / "Рекурентные Нейронные сети" / "RNN - ГОЛОС" /
                               "ГЕЙТ-0" / "измерить-различимость.py"))
NAMES = ("rows-A", "rows-B", "rows-C", "wiki", "narrow", "syn")


def export(folder):
    source = json.loads((folder / "gate0.json").read_text(encoding="utf-8"))
    if set(source["datasets"]) != set(NAMES):
        raise ValueError("Expected A/B/C plus all three controls")
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "gate0.json").open("x", encoding="utf-8") as out:
        json.dump(source, out, indent=2)
    arrays = [np.load(folder / (k + "-err.npy"), allow_pickle=False) for k in NAMES]
    with (RESULTS / "errors.csv").open("x", newline="", encoding="ascii") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(NAMES)
        w.writerows(zip(*arrays, strict=True))


def check():
    raw = np.loadtxt(RESULTS / "errors.csv", delimiter=",", skiprows=1)
    if raw.shape != (256, 6) or not np.isfinite(raw).all() or raw.min() <= 0:
        raise ValueError("Invalid error matrix")
    recorded = json.loads((RESULTS / "gate0.json").read_text(encoding="utf-8"))["datasets"]
    ratios = FORMULAS["ratios"]
    r = {}
    for name, x in zip(NAMES, raw.T):
        stats = ratios(x)
        if not all(np.isclose(v, recorded[name]["ratios"][k], rtol=1e-10)
                   for k, v in stats.items()):
            raise ValueError(name)
        r[name] = stats["R_e0"]
        print(name, "R_e0 %.5f, bootstrap SD %.5f" % (r[name], FORMULAS["bootstrap"](x)["R_e0"][1]))
    if r["wiki"] <= 1 or r["narrow"] <= 1:
        raise ValueError("Degenerate control")
    calibration = (r["wiki"] - 1) / (r["narrow"] - 1)
    d = {k: (v-1)/(r["wiki"]-1) for k,v in r.items()}
    print("control ratio %.4f, lower cutoff %.4f" % (calibration, d["narrow"] + 0.1))
    # Exploratory: independent resampling of windows, not of training runs.
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(2000):
        rb, rw, rn = [ratios(rng.choice(x, size=len(x)))["R_e0"] - 1 for x in raw.T[[1,3,4]]]
        draws.append((rb/rw, rw/rn))
    print("B score and control ratio, bootstrap percentiles 2.5/97.5",
          np.quantile(draws, [0.025, 0.975], axis=0).round(4).tolist())
    for k in NAMES[:3]:
        verdict = ("invalid proxy" if calibration < 2 else "low" if d[k] <= d["narrow"]+0.1
                   else "high" if d[k] >= 0.6 else "partial")
        print(k, "d=%.4f" % d[k], verdict)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        export(Path(sys.argv[1]))
    check()
