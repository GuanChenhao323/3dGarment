"""Can one training-set ease allowance replace the target-specific cap?"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import audit
from score_coupled_images import cohort, displacement
from score_rule_recovery import expected, score
from score_stitch_program import checked as check
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual, solve_local

from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of


def train(paired, first):
    cfg = read(paired / "paired.json")
    path = paired / "program.train.jsonl"
    counts = Counter()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for i, line in enumerate(f, 1):
            h.update(line)
            doc = json.loads(line)
            if doc["split"] != "train":
                raise ValueError("Nontraining record")
            if first and i > 128:
                continue
            counts.update(
                op[2]
                for op in json.loads(target_of(doc))["relations"]
                if op and op[0] == "ease"
            )
    if i != 10000 or h.hexdigest() != cfg["train"]["program"]["sha256"]:
        raise ValueError("Different training split")
    cap = min(counts, key=lambda c: (-counts[c], c))
    return {
        "n": 128 if first else i,
        "ease": sum(counts.values()),
        "distinct": len(counts),
        "mode_ppm": round(1e6 * cap),
        "count": counts[cap],
    }


def measure(ref, doc, base, cap):
    p, ops, err = parse_output(target_of(doc), "program")
    gt, graph = reference(ref)
    proof = base["proof"]["target"]
    if err or ops != proof["methods"]["original"]["ops"]:
        raise ValueError("Changed target")
    proposed = [[*op[:3], cap] if op[0] == "ease" else op for op in ops]
    q = solve_local(p, proposed)
    motion = displacement(p, q)
    if motion > 10.00001:
        raise ValueError("Budget exceeded")
    grade, info = intent_transfer(p, gt, graph)
    initial = info["per_stitch"]
    if (
        compact(initial) != compact(proof["initial"])
        or info["n_gt_match"] != len(gt.stitches)
        or len(ops) != len(gt.stitches)
    ):
        raise ValueError("Changed target map")
    report, _, seen = check(q, grade)
    t2 = int(len(seen) == len(ops) and t2_from_report(report))
    over = sum(int(residual(q, t) > 3) for t in ops)
    post, after = audit(q, gt, graph, initial)
    verified = int(
        t2
        and report["summary"]["T1"]["status"] != "fail"
        and not over
        and post["post_directed"]
        and post["same_match"] == len(ops)
    )
    conf = score(
        expected(gt, graph), json.loads(target_of(doc))["stitches"], proposed, initial
    )
    row = {
        "verified": verified,
        "joint": verified * conf["all"]["full_rule"],
        "t2": t2,
        "over": over,
        "ease": conf["ease"]["three"],
        "full_rule": conf["all"]["full_rule"],
        "iou_ppm": post["iou_ppm"],
        "f1_ppm": post["f1_ppm"],
    }
    rows = base["rows"]["target"]
    outcomes = {m: {k: rows[m][k] for k in row} for m in ("original", "read_ease")}
    if proposed == ops and row != outcomes["original"]:
        raise ValueError("Identity check failed")
    return {
        "has_ease": any(op[0] == "ease" for op in ops),
        "rows": {**outcomes, "mode": row},
        "vertices": {k: panel.vertices.tolist() for k, panel in q.panels.items()},
        "after": after,
    }


def tables(records, train_row):
    result = []
    for tag in ("all", "unflagged", "ease", "unflagged_ease"):
        rows = [
            r
            for r in records
            if ("unflagged" not in tag or not r["flagged"])
            and ("ease" not in tag or r["has_ease"])
        ]
        if not rows:
            continue
        for m in ("mode", "read_ease", "original"):
            seq = [r["rows"][m] for r in rows]
            d = {k: sum(r[k] for r in seq) for k in seq[0]}
            for k in ("iou_ppm", "f1_ppm"):
                d[k] = round(d[k] / len(seq))
            for k in ("t2", "verified", "joint"):
                diffs = [r["rows"][m][k] - r["rows"]["original"][k] for r in rows]
                d[k + "_gain"] = diffs.count(1)
                d[k + "_loss"] = diffs.count(-1)
            result.append(dict(support=tag, n=len(rows), method=m, **d))
    return {"scores.csv": result, "training.csv": [train_row]}


def run(paired, refs, target, lineage, out, first):
    training = train(paired, first)
    rm = read(target / "protocol.json")
    tm = read(target / "all.json")
    lm = read(lineage / "protocol.json")
    lf = read(lineage / "all/done.json")
    source = paired / "program.val.jsonl"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or lm["target"] != digest(target / "all.json")
        or rm["source"] != digest(source)
        or rm["refs"] != digest(refs)
        or rm["helpers"] != signature(rm["helpers"])
        or tm["protocol"] != digest(target / "protocol.json")
        or lf["source"] != digest(lineage / "protocol.json")
    ):
        raise ValueError("Wrong source")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "solve_local_seam_graph",
                    "score_stitch_program",
                    "rematch_coupled_images",
                    "score_rule_recovery",
                )
            ),
            "paired": digest(paired / "paired.json"),
            "lineage": digest(lineage / "all/done.json"),
            "target": digest(target / "all.json"),
            "cap_ppm": training["mode_ppm"],
        },
    )
    key = digest(out / "protocol.json")
    pilot = None if first else read(out / "first/done.json")
    with source.open() as f:
        docs = list(map(json.loads, f))
    files = {}
    group = []
    for i, (ref, doc) in enumerate(zip(cohort(paired, refs), docs, strict=True), 1):
        if first and i > 8:
            break
        name = f"case_{i:03d}.json"
        f = target / f"case_{i:04d}.json"
        base = read(f)
        flags = checked(lineage, lf["files"], i)
        if (
            base["protocol"] != tm["protocol"]
            or base["rank"] != i
            or base["design"] != ref["design_id"]
            or digest(f) != tm["files"][f.name]
            or any(
                doc[k] != ref[k] for k in ("design_id", "garment_id", "images", "split")
            )
        ):
            raise ValueError("Different design")
        if pilot and i <= 8:
            r = checked(out, pilot["files"], i)
        else:
            r = dict(
                source=key,
                rank=i,
                flagged=flags["flagged"],
                **measure(ref, doc, base, training["mode_ppm"] / 1e6),
            )
            record_json(out / name, json.loads(compact(r)))
        group.append(r)
        files[name] = digest(out / name)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, tables(group, training))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("paired", "refs", "target", "lineage", "out"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
