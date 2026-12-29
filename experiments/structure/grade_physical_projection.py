"""Independently score projected Height panels and reference rule correspondence."""

import argparse
import json
from pathlib import Path

from free_boundary_lengths import restore
from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import grade_height_programs as previous
from experiments.structure import project_physical_ratios as proj
from experiments.structure.grade_supervision import paired as intervals
from sewable.gen.stitch_program import compact, expand

STUDY = "physical_ratio_outcomes"
BASE = "e0c8d4dbcc17e9202f98049318f3b197a9edeedefa334137fd42cc6af8472073"
audit = previous.audit
store = proj.store
OLD = ("raw", "equal", "mode", "predicted")
METHODS = (*proj.METHODS, *OLD)
METRICS = (*previous.METRICS, "fixed", "harmed", "lost", "reassigned")
FIELDS = (*audit.FIELDS, *audit.EXTRA)


def evaluate(i, items, sig, ref):
    row, raw, history = items
    if (
        row["input"][proj.DRAW] != sig[proj.DRAW]
        or history["input"][proj.DRAW] != sig[proj.DRAW]
    ):
        raise ValueError("Changed drawing")
    result = {k: history[k] for k in ("group", "unseen", "novel")}
    old = history["scores"]["height"]
    scores = {k: {m: old[k][m] for m in FIELDS} for k in OLD}
    if "rejection" in row:
        if not scores["raw"]["generation_rejected"]:
            raise ValueError("Wrong rejection")
        scores.update({k: dict(scores["raw"]) for k in proj.METHODS})
        return {**result, "scores": scores, "proof": {"failure": row["rejection"]}}
    owner = raw["owners"]["height"]
    draft = raw["entries"][owner]
    obj = draft["drawing"]["geometry"]
    proj.check_rules(row["rules"], len(obj["stitches"]))
    base = scores["raw"]
    initial = history["proof"][owner]["initial"]
    trace = audit.as_trace(initial)
    truth = audit.reference(ref)
    target = audit.expected(*truth)
    p = parse_output(compact(obj), "geometry")[0]
    if (
        not base["valid"]
        or base["peak_um"]
        or base["matched"] != len(trace["oracle"])
        or base["over"] != len(trace["before"])
        or sorted(audit.compare(p, trace["oracle"])) != trace["before"]
    ):
        raise ValueError("Initial reference changed")
    exact = int(
        audit.contour_key(*audit.structure(obj))
        == audit.contour_key(*audit.structure(json.loads(ref["geometry_text"])))
    )
    cache = {}
    proof = {}
    ctx = None
    for k, name in (
        ("predicted", "height_predicted"),
        ("mode", "height_mode"),
        ("equal", "equal"),
    ):
        sol = draft["solutions"][name]
        cache[compact(sol)] = (
            {m: scores[k][m] for m in (*audit.FIELDS, "peak_um")},
            None,
            k,
        )
    for k in proj.METHODS:
        sol = row["solutions"][k]
        key = compact(sol)
        # Replay the pilot without consulting old post-projection scores.
        if key not in cache or i <= 8:
            if ctx is None:
                ctx = audit.mapping_of(p, ref, trace)
                issues = audit.failures(p)
            z, q, proof[k] = audit.geometry(p, ctx, trace, base, issues, sol, exact)
            if key in cache and cache[key][0] != z:
                raise ValueError("Cached outcome drift")
            cache[key] = (z, q, k)
        else:
            z, q, source = cache[key]
            if z["valid"] and q is None:
                q = restore(p, **sol["step"])
                cache[key] = (z, q, source)
            proof[k] = {"reused": source}
        r = audit.program(
            q, z, expand(obj, row["rules"][k]), target, obj["stitches"], trace, exact
        )
        if r["peak_um"] > 10000:
            raise ValueError("Movement budget exceeded")
        if (
            row["rules"][k] == draft["rules"]["height_predicted"]
            and r != scores["predicted"]
        ):
            raise ValueError("Inconsistent repeat")
        scores[k] = r
    return {**result, "scores": scores, "proof": proof}


def decision(a, b, lo):
    flags = {
        "joint": int(lo > 0),
        "verified": int(a["verified"] >= b["verified"]),
        "cuts": int(a["t1_fail"] <= b["t1_fail"]),
        "fidelity": int(
            all(a[m] >= b[m] - 2000 * a["n"] for m in ("iou_sum", "f1_sum"))
        ),
    }
    return {**flags, "advance": int(all(flags.values()))}


def tables(rows):
    totals = {}
    pairs = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Changed denominator")
        for k in METHODS:
            vals = [r["scores"][k] for r in seq]
            sums = {m: sum(z[m] for z in vals) for m in FIELDS}
            sums.update(
                iou_sum=sums["iou_ppm"],
                f1_sum=sums["f1_ppm"],
                peak_um=max(z["peak_um"] for z in vals),
            )
            for m in ("iou_ppm", "f1_ppm", "cd_um"):
                sums[m] = round(sums[m] / n)
            totals[g, k] = {"group": g, "method": k, "n": n, **sums}
            if k == "physical":
                continue
            delta = [
                [r["scores"]["physical"][m] - r["scores"][k][m] for m in METRICS]
                for r in seq
            ]
            pairs.extend(
                {"group": g, "control": k, **v} for v in intervals(seq, METRICS, delta)
            )
    (test,) = [
        r
        for r in pairs
        if (r["group"], r["control"], r["metric"]) == ("all", "classic", "joint")
    ]
    gate = decision(totals["all", "physical"], totals["all", "classic"], test["lo"])
    return {
        "ratio_outcomes.csv": list(totals.values()),
        "ratio_outcome_pairs.csv": pairs,
        "ratio_outcome_gate.csv": [gate],
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / proj.STUDY / "protocol.json")
    old = read(root / previous.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(proj.__file__))
        or old["code"] != digest(Path(previous.__file__))
        or old["refs"] != digest(refs)
        or cfg["paired"] != old["paired"]
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["archives"][proj.DRAW] != old["archives"][proj.DRAW]
        or cfg["spec"] != digest(proj.SPEC)
    ):
        raise ValueError("Wrong projection cohort")
    tag = {
        "archives": {
            proj.STUDY: archive,
            proj.DRAW: proj.DRAW_HASH,
            previous.STUDY: BASE,
        },
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "paired": cfg["paired"],
        "refs": old["refs"],
        "modules": [digest(Path(m.__file__)) for m in (proj, previous, store)],
        "helpers": signature(
            (
                "grade_neutral_joint",
                "score_stitch_program",
                "score_rule_recovery",
                "run_free_boundary",
                "rematch_coupled_images",
                "guard_cut_geometry",
                "free_boundary_lengths",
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
        lambda i, items, sig: evaluate(i, items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
