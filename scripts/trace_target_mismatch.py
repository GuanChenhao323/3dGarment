"""Compare exact target errors with archived harvest geometry and declaration flags."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_seam_reach import write
from audit_stitch_novelty import records
from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from solve_local_seam_graph import residual

from sewable.core.pattern import Pattern
from sewable.gen.train import target_of


def provenance(meta):
    if meta.get("intent_uncertain"):
        return (
            "uncertain_drift"
            if meta.get("uncertain_cause") == "stored_run_drift"
            else "uncertain_other"
        )
    if meta.get("program_mismatch_unexplained"):
        return "unexplained"
    if meta.get("declared_via"):
        return "lineage_factor"
    return "other"


def restore(op, decl):
    a = decl["args"]
    if op[0] != decl["type"] or pair(*op[1:3]) != pair(a["a"], a["b"]):
        raise ValueError("Different relation or endpoints")
    if op[0] == "seam_equal":
        return op
    value = a["r"] if op[0] == "gather" else a["r_max"]
    if tuple(op[1]) != tuple(a["a"]) or abs(value - op[3]) > 0.000501:
        raise ValueError("Different direction or parameter")
    return [*op[:3], value]


def run(root, source, cal, out, pilot):
    manifest = read(cal / "protocol.json")
    path = source / "program.val.jsonl"
    if digest(path) != manifest["source"] or manifest["n"] != (8 if pilot else 500):
        raise ValueError("Calibration cohort changed")
    buckets = defaultdict(list)
    with (cal / "seams.csv").open() as stream:
        for d in csv.DictReader(stream):
            buckets[int(d["rank"])].append(d)
    history = hashlib.sha256()
    counts = defaultdict(Counter)
    per_design = []
    for i, x in enumerate(records(path), 1):
        if i > manifest["n"]:
            break
        gid = x["garment_id"]
        batch = gid.split("__")[0].split("_")[-1]
        if not batch.isdecimal() or Path(gid).name != gid or x["split"] != "val":
            raise ValueError("Invalid validation record")
        folder = root / ("harvest_b" + batch)

        def load(suffix, folder=folder, gid=gid):
            raw = (folder / (gid + "." + suffix + ".json")).read_bytes()
            history.update(hashlib.sha256(raw).digest())
            return json.loads(raw)

        native = Pattern.from_json(load("pattern"))
        decls = {}
        for c in load("constraints")["constraints"]:
            if c["type"] in ("seam_equal", "gather", "ease"):
                k = pair(c["args"]["a"], c["args"]["b"])
                if k in decls:
                    raise ValueError("Ambiguous source")
                decls[k] = c
        p, ops, _ = parse_output(target_of(x), "program")
        if not ops or sorted(pair(s.a, s.b) for s in native.stitches) != [
            pair(*op[1:3]) for op in ops
        ]:
            raise ValueError("Changed source sewing plan")
        per = Counter()
        for j, (op, d) in enumerate(zip(ops, buckets[i], strict=True)):
            c = decls[pair(*op[1:3])]
            archived = residual(native, restore(op, c))
            ratio_only = residual(native, op)
            decoded = residual(p, op)
            if (
                int(d["index"]) != j
                or d["kind"] != op[0]
                or abs(decoded - float(d["decoded_mm"])) > 1e-6
            ):
                raise ValueError("Calibration replay mismatch")
            group = provenance(c["meta"])
            flags = {
                "n": 1,
                "native": archived > 3,
                "ratio_only": ratio_only > 3,
                "decoded": decoded > 3,
                "introduced": archived <= 3 < decoded,
                "removed": decoded <= 3 < archived,
                "failed": int(d["failed"]),
                "blocked": int(d["blocked"]),
            }
            flags = {k: int(v) for k, v in flags.items()}
            counts[group, op[0]].update(flags)
            per.update(flags)
            if group in ("uncertain_drift", "uncertain_other", "unexplained"):
                per.update({"flagged_" + k: v for k, v in flags.items()})
        per_design.append(
            {
                "rank": i,
                **{
                    prefix + k: per[prefix + k]
                    for prefix in ("", "flagged_")
                    for k in flags
                },
            }
        )
    if len(per_design) != manifest["n"] or len(buckets) != len(per_design):
        raise ValueError("Missing validation record")
    out.mkdir(parents=True, exist_ok=False)
    record_json(
        out / "protocol.json",
        {
            "source": digest(path),
            "calibration": digest(cal / "seams.csv"),
            "harvest": history.hexdigest(),
            "code": digest(Path(__file__)),
        },
    )
    write(
        out / "groups.csv",
        [{"source": g, "kind": t, **v} for (g, t), v in sorted(counts.items())],
    )
    write(out / "cases.csv", per_design)
    print(
        "Confirmed",
        len(per_design),
        "targets",
        sum(r["n"] for r in per_design),
        "seams",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "cal", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
