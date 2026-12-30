"""Grade a timing intervention using independent initial and projected correspondence."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import draw_count_conditioned as draw
from experiments.structure import grade_corner_requests as past
from experiments.structure import grade_supervision as comparison
from sewable.gen.stitch_program import compact, expand

audit = past.audit
stats = past.stats
store = draw.store
STUDY = "count_conditioned_grade"
HISTORY = "839370e8531671c83968e8756db59c8c8c545dc6ba7289c0f6ca55242b1edcc4"
ARMS = ("hh", "ha", "ah", "aa", "mode", "equal")
PAIRS = (
    ("aa", "ha"),
    ("ah", "hh"),
    ("aa", "hh"),
    ("ha", "hh"),
    ("aa", "mode"),
    ("aa", "equal"),
)
RAW = past.RAW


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
        method = arm[-1]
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
    row, old, *inputs = items
    if any(row["input"][k] != sig[k] for k in draw.ARCHIVES) or any(
        old["input"][k] != sig[k] for k in (draw.draw.STUDY, *draw.draw.ARCHIVES)
    ):
        raise ValueError("Different generation sources")
    plan, obj, orig, aligned = draw.inputs(inputs, sig)
    rules = {"h": plan["operations"], "a": aligned}
    if (
        row["changed"] != int(rules["a"] != rules["h"])
        or row["h"]["rules"] != rules
        or row["h"]["solutions"]["h"] != orig["solutions"]["image"]
    ):
        raise ValueError("Instruction drift")
    scores = {
        k: old["scores"]["coupled_" + a]
        for k, a in (("hh", "image"), ("mode", "mode"), ("equal", "equal"))
    }
    shift = {
        k: old["shift"]["coupled_" + a]
        for k, a in (("hh", "image"), ("mode", "mode"), ("equal", "equal"))
    }
    shift["ha"] = shift["hh"]
    proof = {}
    original = old["proof"][inputs[0]["owners"]["coupled_image"]]["initial"]
    same_trace = True
    if row["changed"]:
        gt = audit.reference(ref)
        pfree = parse_output(compact(obj), "geometry")[0]
        replay, proof["h"] = assess(
            {**orig, **row["h"]}, ("hh", "ha"), rules, ref, gt, old["exact"], pfree
        )
        if replay["hh"] != scores["hh"] or compact(proof["h"]["initial"]) != compact(
            original
        ):
            raise ValueError("Height control drift")
        scores.update(replay)
    else:
        if not row["same"] or row["h"]["solutions"]["a"] != row["h"]["solutions"]["h"]:
            raise ValueError("Nonidentical replay")
        scores["ha"] = scores["hh"]
    if row["same"]:
        scores.update(aa=scores["ha"], ah=scores["hh"])
        shift.update(aa=shift["hh"], ah=shift["hh"])
    else:
        rec = row["a"]
        d = rec["drawing"]
        motion = 0
        if d["status"] == "ok":
            if audit.structure(d["geometry"]) != audit.structure(obj):
                raise ValueError("New connectivity")
            p = parse_output(compact(d["geometry"]), "geometry")[0]
            ph = parse_output(compact(orig["drawing"]["geometry"]), "geometry")[0]
            motion = round(1000 * audit.displacement(pfree, p))
            if abs(round(1000 * audit.displacement(ph, p)) - row["peak_um"]) > 2:
                raise ValueError("Cross-drawing shift drift")
        shift.update(aa=motion, ah=motion)
        new, proof["a"] = assess(
            {**rec, "peak_from_free_um": motion},
            ("ah", "aa"),
            rules,
            ref,
            gt,
            old["exact"],
            pfree,
        )
        scores.update(new)
        same_trace = (
            proof["a"].get("initial", {}).get("correspondence")
            == original["correspondence"]
        )
    if same_trace and any(
        scores[a]["raw"]["full_rule"] != scores[b]["raw"]["full_rule"]
        for a, b in (("aa", "ha"), ("ah", "hh"))
    ):
        raise ValueError("Same correspondence with different commands")
    return {
        **{k: old[k] for k in ("group", "unseen", "novel", "exact")},
        "scores": scores,
        "proof": proof,
        "shift": shift,
        "unchanged_map": int(same_trace),
        "changed": row["changed"],
        "redrawn": 1 - row["same"],
        "peak_um": row["peak_um"],
    }


def decision(t, pairs):
    a = t["all", "aa", "final"]
    b = t["all", "ha", "final"]
    h = t["all", "hh", "final"]
    (bound,) = [
        r["lo"]
        for r in pairs
        if (r["group"], r["arm"], r["control"], r["metric"])
        == ("all", "aa", "ha", "joint")
    ]
    gate = {
        "paired": bound > 0,
        "controls": a["joint"] >= max(h["joint"], t["all", "mode", "final"]["joint"]),
        "verified": all(a[m] >= z[m] for z in (b, h) for m in ("t2", "verified")),
        "valid": all(
            a["valid"] >= z["valid"] and a["t1_fail"] <= z["t1_fail"] for z in (b, h)
        ),
        "shape": all(
            a[m] >= z[m] - 2000 * a["n"]
            for z in (b, h)
            for m in ("iou_ppm_sum", "f1_ppm_sum")
        ),
    }
    return [
        {**{k: int(v) for k, v in gate.items()}, "advance": int(all(gate.values()))}
    ]


def tables(rows):
    totals = {}
    pairs = []
    split = []
    for g, n in stats.SUPPORT.items():
        pop = [r for r in rows if g == "all" or r[g]]
        if len(pop) != n:
            raise ValueError("Population mismatch")
        for k in ARMS:
            for stage in ("raw", "final"):
                totals[g, k, stage] = stats.summary(g, pop, k, stage)
        for a, b in PAIRS:
            diff = [
                [
                    r["scores"][a]["final"][m] - r["scores"][b]["final"][m]
                    for m in stats.METRICS
                ]
                for r in pop
            ]
            pairs.extend(
                {"group": g, "arm": a, "control": b, **v}
                for v in comparison.paired(pop, stats.METRICS, diff)
            )
        for same in (0, 1):
            seq = [r for r in pop if r["unchanged_map"] == same]
            s = {
                "group": g,
                "same_map": same,
                "n": len(seq),
                "instructions_changed": sum(r["changed"] for r in seq),
                "redrawn": sum(r["redrawn"] for r in seq),
                "max_shift_um": max((r["peak_um"] for r in seq), default=0),
            }
            for m in ("joint", "verified", "complete", "full_rule", "self_pass", "t2"):
                delta = [
                    r["scores"]["aa"]["final"][m] - r["scores"]["ha"]["final"][m]
                    for r in seq
                ]
                s[m + "_gain"] = delta.count(1)
                s[m + "_loss"] = delta.count(-1)
            split.append(s)
    return {
        "conditioned_count_scores.csv": list(totals.values()),
        "conditioned_count_pairs.csv": pairs,
        "conditioned_count_gate.csv": decision(totals, pairs),
        "conditioned_count_maps.csv": split,
    }


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / draw.STUDY / "protocol.json")
    history = read(root / past.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(draw.__file__))
        or cfg["spec"] != digest(draw.SPEC)
        or cfg["paired"] != digest(paired / "paired.json")
        or history["refs"] != digest(refs)
        or history["paired"] != cfg["paired"]
        or history["code"] != digest(Path(past.__file__))
    ):
        raise ValueError("Changed sources")
    tag = {
        "archives": {draw.STUDY: receipt, past.STUDY: HISTORY, **draw.ARCHIVES},
        "refs": history["refs"],
        "paired": cfg["paired"],
        "spec": cfg["spec"],
        "code": digest(Path(__file__)),
        "modules": [digest(Path(q.__file__)) for q in (past, stats, comparison, store)],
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
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
