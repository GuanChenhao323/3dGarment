"""Regrade the frozen S145 interventions using independent geometric matching."""

import argparse
import json
from pathlib import Path

from score_stitch_program import reference

from experiments.structure import audit_novel_counts as old
from experiments.structure import closure_motion as motion
from experiments.structure import closure_timing as src
from experiments.structure import draw_novel_counts as model
from experiments.structure import grade_chord_frame as grader
from sewable.gen.stitch_program import compact

SPEC = Path("docs/timing-rematch.md")
STUDY = "timing_rematch"
ARCHIVES = {src.STUDY: motion.ARCHIVES[src.STUDY], **grader.BASE}
STAGES = ("complete", "verified", "signed_verified", "full_rule", "self_pass")
BINARY = ("valid", "t1_fail", "t2", *STAGES, "signed_joint", "ready")
MEANS = ("iou_ppm", "f1_ppm")


def reason(scores):
    fail = next((k for k in STAGES if not scores[k]), "pass")
    if scores["signed_joint"] != int(fail == "pass"):
        raise ValueError("Disagreement with signed Joint")
    return fail


def evaluate(items, sig, ref, pilot):
    row, prior, dec, draw, v = items
    if (
        row["input"][2] != sig[3]
        or prior["input"][1:3] != sig[2:4]
        or prior["input"][6] != sig[4]
        or v["levels"]["exact"] != row["eligible"]
    ):
        raise ValueError("Changed parent or membership")
    if not row["eligible"]:
        return {"eligible": 0}
    top = v["levels"]
    target = old.structure(json.loads(ref["geometry_text"]))
    gt = reference(ref)
    base = draw["drawings"][draw["owners"]["joint"]]["entries"]["separate"]
    free = {k: prior["scores"]["keep"][k] for k in grader.FIELDS}
    if pilot:
        check, _ = grader.assess(
            base, grader.attach(dec["base"], dec["interval"]), top, ref, target, gt
        )
        if check != free:
            raise ValueError("Baseline drift")
    if row["miss"] != 1 - free["complete"]:
        raise ValueError("Miss membership")
    scores = {"baseline": {**free, "ready": row["baseline"]["ready"]}}
    decl = row["rules"]["full"]
    seen = {}
    proof = {}
    owners = {}
    for k in src.ARMS[1:]:
        t = src.entry(row, k)
        obj = {"drawing": t["drawing"], "solution": t["solution"], "rules": decl}
        owner = seen.setdefault(compact(obj), k)
        owners[k] = owner
        if owner == k:
            z, proof[k] = grader.assess(obj, decl, top, ref, target, gt)
        else:
            z = scores[owner]
        if (
            not z["valid"]
            or z["self_pass"] != t["solved"]["length"]
            or z["t1_fail"] != t["solved"]["cut"]
        ):
            raise ValueError("Fixed-map replay drift")
        scores[k] = {**z, "ready": t["solved"]["ready"]}
    return {
        "eligible": 1,
        "miss": row["miss"],
        "image": row["image"],
        "gain": int(scores["full"]["ready"] > scores["late"]["ready"]),
        "scores": scores,
        "owners": owners,
        "proof": proof,
    }


def summarize(sub, head):
    totals = []
    pairs = []
    for k in src.ARMS:
        rows = [r[k] for r in sub]
        counts = {m: sum(t[m] for t in rows) for m in BINARY}
        means = {m: round(sum(t[m] for t in rows) / len(rows)) for m in MEANS}
        stages = [reason(t) for t in rows]
        totals.append(
            {
                **head,
                "arm": k,
                **counts,
                **means,
                **{"first_" + m: stages.count(m) for m in STAGES},
            }
        )
    for a, b in (
        *zip(src.ARMS[1:], src.ARMS[:-1], strict=True),
        ("full", "late"),
        ("full", "baseline"),
    ):
        row = {**head, "a": a, "b": b}
        for m in BINARY:
            diff = [t[a][m] - t[b][m] for t in sub]
            row[m + "_gain"] = diff.count(1)
            row[m + "_loss"] = diff.count(-1)
        pairs.append(row)
    return totals, pairs


def tables(rows):
    totals = []
    transitions = []
    for group, n in (("eligible", 177), ("miss", 59), ("image", 4), ("gain", 57)):
        sub = [r["scores"] for r in rows if r.get(group)]
        if len(sub) != n:
            raise ValueError("Unexpected group")
        a, b = summarize(sub, {"group": group, "n": n})
        totals.extend(a)
        transitions.extend(b)
    return {"timing_rematch.csv": totals, "timing_rematch_pairs.csv": transitions}


def run(root, paired, refs, published):
    old.private(root)
    cohort = old.cohort(paired, refs)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "paired": old.digest(paired / "paired.json"),
        "refs": old.digest(refs),
        "grader": old.digest(Path(grader.__file__)),
        "match": old.digest(Path(model.match.__file__)),
        "redraw": old.digest(Path("scripts/grade_redraw.py")),
        "source": old.digest(Path(src.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(path, f, i) for path, f in arc]
            z = evaluate(items, sig, cohort[i - 1], i <= 8)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
