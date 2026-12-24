"""Cluster the locked protection contrasts by independent target keys."""

import argparse
import csv
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read, record_json

from experiments.structure import grade_protect_raw as prev

SPEC = Path("docs/protection-groups.md")
STUDY = "protection_groups"
GROUP = "grouped_generation"
ARCHIVES = {
    GROUP: "5078bbd459ab23be96106677bae78b22c257198267d6a077591dd14e6c39e25c",
    prev.STUDY: "204b5fafda711875bf4c753c5310d23b01b912932c84da7413678b051b3399e5",
}
PAIRS = (
    ("least_emitted", "original_emitted"),
    ("least_procedure", "original_procedure"),
    ("least_emitted", "least_procedure"),
)
FIELDS = ("t2", "verified", "joint", "fixed", "broken", "directed", "saved")
CHECK = Path("reports/protect_pairs.csv")


def vector(result, key):
    if result is None:
        return np.zeros(len(FIELDS))
    mode, k = key.split("_")
    x = dict(zip(prev.FIELDS, result[k][mode], strict=True))
    return np.array([x[z] for z in FIELDS])


def gates(rows):
    m = {(x["grouping"], x["a"], x["b"], x["metric"]): x for x in rows}
    safe = whole = True
    for key in ("contour", "sewn"):
        broken = m[(key, *PAIRS[0], "broken")]
        net = m[(key, *PAIRS[0], "directed")]
        safe &= (
            broken["leave_max"] < 0
            and broken["equal_ppm"] < 0
            and net["leave_min"] > 0
            and net["equal_ppm"] > 0
        )
        whole &= all(
            m[(key, *PAIRS[2], k)]["lo_ppm"] > 0 for k in ("verified", "joint")
        )
    return {"transfer": int(safe), "whole": int(whole)}


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)) or sum(
        r["reject"] for r in rows
    ) != 32:
        raise ValueError("Cohort mismatch")
    x = np.array([r["delta"] for r in rows], dtype=float)
    with CHECK.open(encoding="ascii") as f:
        parent = {(r["a"], r["b"], r["metric"]): r for r in csv.DictReader(f)}
    out = []
    keys = [(*pair, z) for pair in PAIRS for z in FIELDS]
    for k, n in (("contour", 325), ("sewn", 262)):
        labels = [r[k] for r in rows]
        if len(set(labels)) != n:
            raise ValueError("Changed target partition")
        for (a, b, z), d, v in zip(keys, x.T, cluster(labels, x), strict=True):
            ref = parent[a, b, z]
            gains, losses = int((d > 1e-9).sum()), int((d < -1e-9).sum())
            if (gains, losses, v["delta_ppm"]) != tuple(
                int(ref[q]) for q in ("up", "down", "diff_millionths")
            ):
                raise ValueError("Parent contrast drift")
            if z == "saved":
                totals = {}
                for tag, amt in zip(labels, d, strict=True):
                    totals[tag] = totals.get(tag, 0.0) + amt
                hi, lo = max(totals.values()), min(totals.values())
                for name, value in zip(
                    ("max_gain", "min_gain", "leave_min", "leave_max"),
                    (hi, lo, d.sum() - hi, d.sum() - lo),
                    strict=True,
                ):
                    v[name] = round(float(value), 6)
            out.append(
                {
                    "grouping": k,
                    "a": a,
                    "b": b,
                    "metric": z,
                    "n": len(rows),
                    "gains": gains,
                    "losses": losses,
                    "sum_micro": round(d.sum() * 1e6),
                    **v,
                }
            )
    return {"protection_groups.csv": out, "protection_decision.csv": [gates(out)]}


def run(val, adr, refs, root, published):
    prev.base.private(root)
    hashes, get, *_ = prev.base.load_sources(val, adr, refs)
    arc = {k: prev.src.src.bind(root / k, h) for k, h in ARCHIVES.items()}
    for k, field in ((GROUP, "inputs"), (prev.STUDY, "sources")):
        meta = read(root / k / "protocol.json")
        if meta[field] != hashes or meta["refs"] != digest(refs):
            raise ValueError("Inconsistent archive")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "pairs": digest(CHECK),
        "grader": digest(Path(prev.__file__)),
        "cluster": digest(Path("scripts/cluster_plan_rules.py")),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            file = root / GROUP / key
            if digest(file) != arc[GROUP][key]:
                raise ValueError("Grouping drift")
            group = read(file)
            _, _, sig = get(i)
            scores = prev.base.archive(root / prev.STUDY, arc[prev.STUDY], i)
            if group["input"] != sig or group["rank"] != i or scores["rank"] != i:
                raise ValueError("Unpaired")
            r = scores["result"]
            d = np.concatenate([vector(r, a) - vector(r, b) for a, b in PAIRS])
            rows.append(
                {
                    "rank": i,
                    "input": [v[key] for v in arc.values()],
                    "reject": r is None,
                    "delta": d.tolist(),
                    "contour": group["contour"],
                    "sewn": group["sewn"],
                }
            )
        prev.src.writer.save(
            out, part, rows, published, tables(rows) if n == 500 else None
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
