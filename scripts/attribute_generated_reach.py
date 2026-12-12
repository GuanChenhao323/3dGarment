"""Audit fixed E0 violations against their own matched target geometry and harvest flags."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_seam_reach import inputs, write
from audit_stitch_novelty import records
from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from solve_local_seam_graph import residual
from trace_target_mismatch import provenance, restore

GROUPS = ("flagged", "outside", "within")


def source_map(p, grade):
    result = {}
    for c in grade.constraints:
        if c.meta.get("source") != "gt_match":
            continue
        s = p.stitches[c.meta["stitch"]]
        a, b = c.meta["gt_edges"]
        if tuple(c.args["a"]) == s.b:
            a, b = b, a
        if pair(s.a, s.b) != pair(c.args["a"], c.args["b"]):
            raise ValueError("Changed match order")
        result[pair(s.a, s.b)] = [a, b]
    return result


def run(root, audit, reach, out, pilot):
    if digest(reach / "all/cases.csv") != digest(
        Path("reports/generated_reach_453.csv")
    ):
        raise ValueError("Different replay")
    prev = read(reach / "all/protocol.json")
    if (
        prev["scores"] != digest(audit / "all/scores.csv")
        or prev["reference"] != read(audit / "all/protocol.json")["reference"]
    ):
        raise ValueError("Changed references")
    with (reach / "all/cases.csv").open() as f:
        cases = list(csv.DictReader(f))
    errors = defaultdict(dict)
    with (reach / "all/violations.csv").open() as f:
        for r in csv.DictReader(f):
            errors[int(r["rank"])][int(r["index"])] = r
    gids = [r["garment_id"] for r in records(root / "pilot4b/geomonly/raw.jsonl")]
    history = hashlib.sha256()
    rows = []
    for i, status, case in inputs(root, audit, pilot):
        base = cases[i - 1]
        if int(base["rank"]) != i or base["status"] != status:
            raise ValueError("Different enrollment")
        counts = Counter()
        if case:
            p, gt, _, grade, ops = case
            gid = gids[i - 1]
            batch = gid.split("__")[0].split("_")[-1]
            if not batch.isdecimal() or Path(gid).name != gid:
                raise ValueError("Invalid record")
            raw = (
                root / ("harvest_b" + batch) / (gid + ".constraints.json")
            ).read_bytes()
            history.update(hashlib.sha256(raw).digest())
            declarations = {}
            for c in json.loads(raw)["constraints"]:
                if c["type"] in ("seam_equal", "gather", "ease"):
                    k = pair(c["args"]["a"], c["args"]["b"])
                    if k in declarations:
                        raise ValueError("Nonunique declaration")
                    declarations[k] = c
            mapping = source_map(p, grade)
            for j, op in enumerate(ops):
                refs = mapping[pair(*op[1:3])]
                gt_op = [op[0], *refs, *op[3:]]
                c = declarations[pair(*refs)]
                restore(gt_op, c)
                flagged = provenance(c["meta"]) in (
                    "uncertain_drift",
                    "uncertain_other",
                    "unexplained",
                )
                group = (
                    "flagged"
                    if flagged
                    else "outside" if residual(gt, gt_op) > 3 else "within"
                )
                counts[group, "matched"] += 1
                value = residual(p, op)
                d = errors[i].get(j)
                if (value > 3) != (d is not None):
                    raise ValueError("Different initial violation")
                if d:
                    if d["kind"] != op[0] or abs(float(d["initial_mm"]) - value) > 1e-6:
                        raise ValueError("Different operation")
                    counts[group, "over"] += 1
                    for k in ("failed", "impossible"):
                        counts[group, k] += int(d[k])
        row = {"rank": i, "status": status}
        for key in ("matched", "over", "failed", "impossible"):
            if sum(counts[g, key] for g in GROUPS) != int(base[key]):
                raise ValueError("Different count")
            row.update({g + "_" + key: counts[g, key] for g in GROUPS})
        rows.append(row)
        if i % 100 == 0:
            print(i, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "counts.csv", rows)
    record_json(
        out / "protocol.json",
        {
            "source": history.hexdigest(),
            "script": digest(Path(__file__)),
            "errors": digest(reach / "all/violations.csv"),
            "cohort": digest(reach / "all/cases.csv"),
            "n": len(rows),
        },
    )
    print({k: sum(r[k] for r in rows) for k in list(rows[0])[2:]})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "audit", "reach", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
