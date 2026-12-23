"""Compare signed stitch correspondences before and after projection on Vector drawings."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import changes
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import checked as inspect
from score_stitch_program import matched_ops, parse_output, reference
from solve_local_seam_graph import residual

from experiments.structure import audit_vector_correspondence as prev
from experiments.structure import interval_matching as alg
from sewable.eval import metrics
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact, expand

old = prev.old
STUDY = "audit_vector_intervals"
SPEC = Path("docs/vector-intervals.md")
ARCHIVES = {
    "draw": old.src.DRAW,
    "joint_ease": old.src.RULE,
    "audit_ease": old.ATTACH,
    prev.STUDY: "e0884cc2fc2bb643e8a85cef713a86a2833e5f6c0354e0213672295b93611936",
}
MODES = ("original", "runs", "dense")
FIELDS = (
    "complete",
    "signed",
    "post_signed",
    "verified",
    "joint",
    "signed_verified",
    "signed_joint",
)


def assignments(p, gt):
    panels = {a: b for a, b, _ in metrics.match_panels(p, gt)["pairs"]}
    result = alg.evaluate(p, gt, panels)
    if result is None:
        return {k: {"complete": 0, "signed": 0, "mapping": []} for k in MODES}
    return {k: result[0][k] for k in MODES}


def transfer(p, gt, truth, record):
    table = dict(record["mapping"])

    def assigned(a, b, align="centroid", max_cost_mm=None):
        if align != "centroid" or max_cost_mm is not None:
            raise ValueError("Different convention")
        return {i: j for (x, i), (y, j) in table.items() if x == a.name and y == b.name}

    with patch.object(metrics, "match_edges", assigned):
        grade, info = intent_transfer(p, gt, truth)
    ops = matched_ops(grade)
    if info["n_declared"] or not (len(ops) == len(p.stitches) == len(gt.stitches) > 0):
        raise ValueError("Bad full map")
    return grade, info["per_stitch"], ops


def grade(p, q, obj, codes, gt, truth, a, b):
    if not a["complete"]:
        return dict.fromkeys(FIELDS, 0)
    g, links, ops = transfer(p, gt, truth, a)
    report, _, seen = inspect(q, g)
    stable = False
    if b["complete"]:
        _, later, post = transfer(q, gt, truth, b)
        stable = changes(links, later)["same_match"] == len(ops) and all(
            residual(q, x) <= 3 for x in post
        )
    valid = int(
        stable
        and report["summary"]["T1"]["status"] != "fail"
        and all(residual(q, x) <= 3 for x in ops)
        and len(seen) == len(ops)
        and t2_from_report(report)
    )
    commands = expand(obj, codes)
    correct = score(expected(gt, truth), obj["stitches"], commands, links)["all"][
        "full_rule"
    ]
    joint = valid * correct * int(all(residual(q, x) <= 3 for x in commands))
    signed = a["signed"] * b["signed"]
    return {
        "complete": 1,
        "signed": a["signed"],
        "post_signed": signed,
        "verified": valid,
        "joint": joint,
        "signed_verified": signed * valid,
        "signed_joint": signed * joint,
    }


def audit(raw, codes, attachment, prior, ref):
    entry = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
    obj = entry["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    q = restore(p, **entry["solution"]["step"])
    gt, truth = reference(ref)
    before = assignments(p, gt)
    after = assignments(q, gt) if any(v["complete"] for v in before.values()) else None
    results = {}
    cache = {}
    for m in MODES:
        a = before[m]
        b = after[m] if after else None
        key = compact([a, b])
        if key not in cache:
            cache[key] = grade(
                p, q, obj, codes["policies"]["interval"], gt, truth, a, b
            )
        results[m] = cache[key]
    v = attachment["scores"]["interval"]
    if any(
        v[k] != results["original"][k] or v[k] != prior["scores"]["vector"][k]
        for k in ("complete", "verified", "joint")
    ):
        raise ValueError("Changed original grade")
    if any(z["signed"] > prior["levels"]["oriented"] for z in results.values()):
        raise ValueError("Impossible signed order")
    extra = prev.subset(prior, "either")
    return {
        "unseen": prior["unseen"],
        "novel": prior["novel"],
        "either": int(extra),
        "edges": int(extra and prior["alignment"] == "edge_assignment"),
        "before": before,
        "after": after,
        "scores": results,
    }


def tables(rows):
    totals = []
    pairs = []
    for tag, count in (
        ("all", 500),
        ("unseen", 111),
        ("novel", 42),
        ("either", 16),
        ("edges", 10),
    ):
        seq = [r for r in rows if tag == "all" or r[tag]]
        if len(seq) != count:
            raise ValueError("Wrong denominator")
        for m in MODES:
            totals.append(
                {
                    "subset": tag,
                    "mode": m,
                    "n": count,
                    **{f: sum(r["scores"][m][f] for r in seq) for f in FIELDS},
                }
            )
        for k, c in (("runs", "original"), ("dense", "runs")):
            for f in FIELDS:
                diff = [r["scores"][k][f] - r["scores"][c][f] for r in seq]
                pairs.append(
                    {
                        "subset": tag,
                        "mode": k,
                        "control": c,
                        "metric": f,
                        "gain": diff.count(1),
                        "loss": diff.count(-1),
                        "maps_changed": sum(
                            r["before"][k]["mapping"] != r["before"][c]["mapping"]
                            for r in seq
                        ),
                    }
                )
    return {"vector_intervals.csv": totals, "vector_interval_pairs.csv": pairs}


def run(root, paired, refs, published):
    private(root)
    archives = [(root / d, old.src.orig.bind(root / d, h)) for d, h in ARCHIVES.items()]
    if (
        digest(paired / "geometry.val.jsonl") != old.src.IMAGES
        or digest(refs) != read(root / old.STUDY / "protocol.json")["refs"]
    ):
        raise ValueError("Changed split")
    targets = cohort(paired, refs)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "refs": digest(refs),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            old.base.check(out, part)
        if part == "all":
            old.base.check(out, "first")
        files = {}
        rows = []
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            payload = audit(*[checked(d, ff, i) for d, ff in archives], targets[i - 1])
            obj = {"rank": i, "source": digest(out / "protocol.json"), **payload}
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != json.loads(compact(obj)):
                raise ValueError("Changed grade")
            files[f.name] = digest(f)
            rows.append(obj)
            if i % 100 == 0:
                print(i, flush=True)
        reports = tables(rows) if part == "all" else {}
        if not published:
            finish(out, part, files, reports)
        old.base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale table")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
