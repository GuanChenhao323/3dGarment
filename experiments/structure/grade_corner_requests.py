"""Check raw and projected drawings independently, including every generated failure."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import corner_stats as stats
from experiments.structure import draw_corner_requests as draw
from experiments.structure import grade_cross_reader as past
from sewable.gen.stitch_program import compact, expand

audit = past.audit
store = past.store
STUDY = "corner_grade"
HISTORY = "a90831e739cac367929d1e66ee0fdac8072d20b8047192871213e27302b88562"
RAW = {"status": "ok", "step": {"solution": {}, "factor": 0.0}}


def assess(record, arms, rules, ref, gt, exact, pfree):
    d = record["drawing"]
    if d["status"] != "ok":
        if "solutions" in record:
            raise ValueError("Invalid solution")
        z = dict.fromkeys((*audit.FIELDS, *audit.EXTRA), 0)
        z["generation_rejected"] = 1
        return {k: {"raw": z, "final": z} for k in arms}, {"rejection": d["status"]}
    obj = d["geometry"]
    base, tr, p = audit.initial(d, *gt, None)
    shift = audit.displacement(pfree, p)
    if abs(1000 * shift - record["peak_from_free_um"]) > 2:
        raise ValueError("Initial motion changed")
    trace = audit.as_trace(tr)
    ctx = audit.mapping_of(p, ref, trace)
    issues = audit.failures(p)
    truth = audit.expected(*gt)
    known = {}
    proof = {"initial": tr, "solutions": {}}
    scores = {}
    for arm in arms:
        method = draw.ARMS[arm][2]
        codes = record["rules"][method]
        if codes != rules[method]:
            raise ValueError("Request drift")
        ops = expand(obj, codes)
        scores[arm] = {}
        for stage, sol in (("raw", RAW), ("final", record["solutions"][method])):
            key = compact(sol)
            if key not in known:
                z, q, detail = audit.geometry(p, ctx, trace, base, issues, sol, exact)
                who = arm + "_" + stage
                proof["solutions"][who] = detail
                known[key] = z, q, who
            z, q, who = known[key]
            proof[arm + "_" + stage] = who
            r = audit.program(q, z, ops, truth, obj["stitches"], trace, exact)
            if r["peak_um"] > (0 if stage == "raw" else 10000):
                raise ValueError("Budget")
            scores[arm][stage] = r
        if scores[arm]["raw"]["full_rule"] != scores[arm]["final"]["full_rule"]:
            raise ValueError("Changed mapping")
    return scores, proof


def evaluate(items, sig, ref):
    row, hist, data, src = items
    if row["input"] != {k: sig[k] for k in draw.ARCHIVES} or any(
        hist["input"][k] != sig[k] for k in draw.ARCHIVES
    ):
        raise ValueError("Misaligned cases")
    original = draw.source.entry(data)["drawing"]
    plan = src["plans"]["height"]
    rules = draw.requests(plan)
    gt = audit.reference(ref)
    free = original["geometry"]
    pfree = parse_output(compact(free), "geometry")[0]
    target = audit.structure(json.loads(ref["geometry_text"]))
    exact = past.past.prior.levels(audit.structure(free), target)["exact"]
    if (
        set(row["owners"]) != set(stats.ARMS)
        or row["drawings"]["free_image"]["drawing"] != original
    ):
        raise ValueError("Free mismatch")
    scores = {}
    proof = {}
    shift = {}
    for name, entry in row["drawings"].items():
        arms = [k for k in stats.ARMS if row["owners"][k] == name]
        for a in arms:
            m, c, _ = draw.ARMS[a]
            o, v, _ = draw.ARMS[name]
            if o != m or (c != v and rules[c] != rules[v]):
                raise ValueError("Changed drawing condition")
            shift[a] = entry["peak_from_free_um"]
        d = entry["drawing"]
        if d["status"] == "ok" and audit.structure(d["geometry"]) != audit.structure(
            free
        ):
            raise ValueError("Changed contour topology")
        group, proof[name] = assess(entry, arms, rules, ref, gt, exact, pfree)
        scores.update(group)
    for k in ("image", "mode", "equal"):
        new = scores["free_" + k]
        for stage, old in (("raw", "raw"), ("final", k)):
            orig = hist["scores"]["height"][old]
            fields = (*audit.FIELDS, "peak_um") if stage == "raw" else orig
            if any(new[stage][t] != orig[t] for t in fields):
                raise ValueError("Changed baseline")
    return {
        **{k: hist[k] for k in ("group", "unseen", "novel")},
        "scores": scores,
        "proof": proof,
        "shift": shift,
        "exact": exact,
    }


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / draw.STUDY / "protocol.json")
    history = read(root / past.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(draw.__file__))
        or cfg["spec"] != digest(draw.train.SPEC)
        or cfg["paired"] != digest(paired / "paired.json")
        or history["refs"] != digest(refs)
        or history["paired"] != cfg["paired"]
        or tuple(draw.ARMS) != stats.ARMS
    ):
        raise ValueError("Study drift")
    tag = {
        "archives": {draw.STUDY: receipt, past.STUDY: HISTORY, **draw.ARCHIVES},
        "refs": history["refs"],
        "paired": cfg["paired"],
        "spec": cfg["spec"],
        "code": digest(Path(__file__)),
        "stats": digest(Path(stats.__file__)),
        "helpers": signature(
            (
                "grade_neutral_joint",
                "run_free_boundary",
                "score_stitch_vertex",
                "grade_port_stream",
                "score_rule_recovery",
                "score_coupled_images",
                "cluster_plan_rules",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        stats.tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
