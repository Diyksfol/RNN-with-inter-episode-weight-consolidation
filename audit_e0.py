"""Recompute E0 report 15 from numeric observations, using only the standard library."""
import csv
import hashlib
import io
import math
import sys
import zipfile
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
TABLE = ROOT / "results/e0.csv"
FIELDS = ("arm", "src", "cycle", "age", "born", "ce_bits")
ARMS = ("close", "close_narrow")
STREAMS = ("pick", "hictrl", "nopick", "pick_ext", "hictrl_ext", "nopick_ext")


def export(archive):
    fingerprint = hashlib.sha256(archive.read_bytes()).hexdigest()
    if fingerprint != "6f10b289708f73f74b46d10d25f005c373d37de2c6f6dfe7ba934bd2be33ad40":
        raise ValueError("Unexpected E0 archive")
    TABLE.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z, TABLE.open("x", encoding="ascii", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for arm in ARMS:
            data = z.read(arm + "/probe.csv").decode("utf-8")
            for row in csv.DictReader(io.StringIO(data)):
                if row["src"] in STREAMS:
                    writer.writerow(dict(arm=arm, **{k: row[k] for k in FIELDS[1:]}))


def compute():
    observations = {}
    with TABLE.open(encoding="ascii", newline="") as f:
        for row in csv.DictReader(f):
            arm, src = row["arm"], row["src"]
            cycle, age, born = (int(row[k]) for k in FIELDS[2:5])
            value = float(row["ce_bits"])
            key = arm, src, born, age
            if (arm not in ARMS or src not in STREAMS or cycle != born + max(0, age)
                    or not 1 <= born <= cycle <= 30 or not -1 <= age <= 8
                    or not math.isfinite(value) or value <= 0 or key in observations):
                raise ValueError(key)
            observations[key] = value
    if len(observations) != 3168:
        raise ValueError("Incomplete observation table")
    for arm in ARMS:
        for age in range(9):
            # Use the same 18 birth cohorts for the entire curve.
            retention, address = {}, {}
            for src in STREAMS:
                pairs = [(observations[arm, src, born, -1],
                          observations[arm, src, born, age],
                          observations[arm, src, born + age, -1]) for born in range(5, 23)]
                retention[src] = mean(before - old for before, old, fresh in pairs)
                address[src] = mean(old - fresh for before, old, fresh in pairs)
            yield dict(arm=arm, age=age, retention=retention, address=address,
                       self_gap=retention["pick"] - retention["hictrl"],
                       external_gap=retention["pick_ext"] - retention["hictrl_ext"])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        export(Path(sys.argv[1]))
    for row in compute():
        if row["age"] == 8:
            print(row["arm"], "age 8, 18 cohorts, bits/token")
            for key in ("retention", "address"):
                print(key, {k: round(v, 4) for k, v in row[key].items()})
            print("self gap %.4f, external gap %.4f" % (row["self_gap"], row["external_gap"]))
