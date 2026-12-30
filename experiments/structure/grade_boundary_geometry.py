"""Independently grade Joint boundary outputs against the archived Height pipeline."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draw_boundary_geometry as pred
from experiments.structure import grade_count_transfer as prior
from experiments.structure import grade_supervision as comparison
from sewable.gen.stitch_program import compact, expand

base = prior.base
audit = prior.audit
store = pred.store
STUDY = "grade_boundary_geometry_v2"
FIRST_CODE = "d11f6f96a9578afa2d24c635e6ce914e7f9c7a5af4b6f921e357531ce936eeec"
FIRST_RECEIPT = "945c7287339becc93629e3df4c9514e9367f684b95911de87229146d14e95867"
BOUNDARY = "7168ea81ebfc64518c4fbe9363a3967f46901ada5c316dfb5585a297066cd55c"
HISTORY = "e73183149fdf3a1d5aba68c3817165c3cf6ada9acc48e64825b7d0b73d2ec34e"
JOINT = ("raw", *pred.POLICIES)
COMMON = ("raw", "equal", "mode", "predicted", "aligned")
PAIRS = (
    *(("joint_" + k, "height_" + k) for k in COMMON),
    *(("joint_aligned", "joint_" + k) for k in JOINT if k != "aligned"),
)
METRICS = (*base.METRICS, "valid", "cd_um")
RAW = {"status": "ok", "step": {"solution": {}, "factor": 0.0}}


def grade(items, sig, ref):
    current, history, top, old, *parents = items
    if (
        any(current["input"][k] != sig[k] for k in pred.ARCHIVES)
        or any(
            history["input"][k] != sig[k]
            for k in (pred.height.STUDY, *pred.height.INPUTS, base.STUDY)
        )
        or any(
            top["input"][k] != sig[k] for k in ("height_draw", "boundary_energy_plans")
        )
        or any(top[k] != history[k] for k in ("group", "novel", "unseen"))
    ):
        raise ValueError("Mismatched grades")
    plan, same, entry, rules = pred.prepare(parents, sig)
    d = current["drawing"]
    ts = top["outputs"]
    shared = ts["joint"]
    if (
        int(same) != current["same"]
        or current["fallback"] != parents[1]["fallback"]
        or (same and d != entry["drawing"])
    ):
        raise ValueError("Drawing drift")
    scores = {"height_" + k: history["scores"][k] for k in COMMON}
    result = {
        **{k: history[k] for k in ("group", "novel", "unseen")},
        "same": int(same),
        "computed": current.get("computed", 0),
        "fallback": current["fallback"],
        "exact": {a: ts[a]["exact"] for a in ("joint", "height")},
        "scores": scores,
        "proof": {},
    }
    if d["status"] != "ok":
        if current["rejection"] != d["status"]:
            raise ValueError("Invalid failure")
        z = dict.fromkeys((*audit.FIELDS, *audit.EXTRA), 0)
        z["generation_rejected"] = 1
        scores.update({"joint_" + k: {**z, **base.decompose(z, shared)} for k in JOINT})
        return result
    obj = d["geometry"]
    if current["rules"] != rules or obj["stitches"] != plan["stitches"]:
        raise ValueError("Archive no longer agrees with issued operations")
    if same:
        if any(
            ts["height"][m] != shared[m] for m in ("incidence", "oriented", "exact")
        ):
            raise ValueError("Shared actions differ structurally")
    else:
        status = base.levels(
            audit.structure(obj), audit.structure(json.loads(ref["geometry_text"]))
        )
        if any(status[m] != shared[m] for m in ("incidence", "oriented", "exact")):
            raise ValueError("Different structure")
    proof = result["proof"]
    known = {}

    def remember(code, solution, k, z):
        known[compact([code, solution])] = (k, z)

    if same:
        for k, name in (
            ("equal", "equal"),
            ("mode", "height_mode"),
            ("predicted", "height_predicted"),
        ):
            remember(
                entry["rules"][name],
                entry["solutions"][name],
                "height_" + k,
                history["scores"][k],
            )
        for k in ("aligned", "type"):
            extra = parents[2]
            remember(
                extra["rules"][k],
                extra["solutions"][k],
                "height_" + k,
                history["scores"][k],
            )
        remember(None, RAW, "height_raw", history["scores"]["raw"])
    ready = False
    for k in JOINT:
        name = "joint_" + k
        sol = RAW if k == "raw" else current["solutions"][k]
        codes = None if k == "raw" else rules[k]
        key = compact([codes, sol])
        if key in known:
            owner, scores[name] = known[key]
            proof[k] = {"reused": owner}
            continue
        if not ready:
            gt = audit.reference(ref)
            initial, tr, p = audit.initial(d, *gt, None)
            if same and compact(tr) != compact(
                old["proof"][parents[4]["owners"]["height"]]["initial"]
            ):
                raise ValueError("Initial transfer drift")
            proof["initial"] = tr
            trace = audit.as_trace(tr)
            ctx = audit.mapping_of(p, ref, trace)
            issues = audit.failures(p)
            target = audit.expected(*gt)
            ready = True
        exact = shared["exact"]
        z, q, proof[k] = audit.geometry(p, ctx, trace, initial, issues, sol, exact)
        r = audit.program(
            q,
            z,
            expand(obj, codes if codes is not None else rules["equal"]),
            target,
            obj["stitches"],
            trace,
            exact,
        )
        r.update(base.decompose(r, shared))
        if r["peak_um"] > (0 if k == "raw" else 10000):
            raise ValueError("Movement limit")
        scores[name] = r
        remember(codes, sol, name, r)
    return result


def tables(rows):
    scores = {}
    paired = []
    stages = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        pop = [r for r in rows if g == "all" or r[g]]
        if len(pop) != n:
            raise ValueError("Cohort drift")
        for arm in sorted(rows[0]["scores"]):
            seq = [r["scores"][arm] for r in pop]
            totals = {k: sum(v[k] for v in seq) for k in seq[0]}
            totals.update(
                iou_sum=totals["iou_ppm"],
                f1_sum=totals["f1_ppm"],
                peak_um=max(v["peak_um"] for v in seq),
            )
            for m in ("iou_ppm", "f1_ppm", "cd_um"):
                totals[m] = round(totals[m] / n)
            if arm.endswith("_raw"):
                for k in (
                    *audit.EXTRA,
                    "wrong",
                    "downstream",
                    "ordered_joint",
                    "off_order",
                ):
                    totals[k] = 0
            scores[g, arm] = {"group": g, "arm": arm, "n": n, **totals}
        for a, b in PAIRS:
            keys = [
                k
                for k in METRICS
                if not b.endswith("_raw")
                or k not in ("joint", "self_pass", "full_rule")
            ]
            diff = [[r["scores"][a][m] - r["scores"][b][m] for m in keys] for r in pop]
            paired.extend(
                {"group": g, "arm": a, "control": b, **z}
                for z in comparison.paired(pop, keys, diff)
            )
        for level in ("both", "gain", "loss", "neither"):

            def change(r):
                return (("neither", "gain"), ("loss", "both"))[r["exact"]["height"]][
                    r["exact"]["joint"]
                ]

            part = [v for v in pop if change(v) == level]
            z = {
                "group": g,
                "exact_state": level,
                "n": len(part),
                **{
                    k: sum(r[k] for r in part) for k in ("same", "computed", "fallback")
                },
            }
            for m in ("joint", "verified", "full_rule", "complete", "t2"):
                diff = [
                    r["scores"]["joint_aligned"][m] - r["scores"]["height_aligned"][m]
                    for r in part
                ]
                z[m + "_gain"] = diff.count(1)
                z[m + "_loss"] = diff.count(-1)
            stages.append(z)
    a = scores["all", "joint_aligned"]
    h = scores["all", "height_aligned"]
    (primary,) = [
        r
        for r in paired
        if (r["group"], r["arm"], r["control"], r["metric"])
        == ("all", "joint_aligned", "height_aligned", "joint")
    ]
    flags = {
        "paired": int(primary["lo"] > 0),
        "controls": int(
            a["joint"]
            >= max(scores["all", k]["joint"] for k in ("joint_mode", "joint_predicted"))
        ),
        "valid": int(all(a[m] >= h[m] for m in ("valid", "verified", "t2"))),
        "cuts": int(a["t1_fail"] <= h["t1_fail"]),
        "shape": int(all(a[m] >= h[m] - 2000 * a["n"] for m in ("iou_sum", "f1_sum"))),
    }
    return {
        "boundary_geometry_scores.csv": list(scores.values()),
        "boundary_geometry_pairs.csv": paired,
        "boundary_geometry_gate.csv": [{**flags, "advance": int(all(flags.values()))}],
        "boundary_geometry_changes.csv": stages,
    }


def run(root, paired, refs, archive, full, published, reuse=False):
    drawing = read(root / pred.STUDY / "protocol.json")
    hist = read(root / prior.STUDY / "protocol.json")
    if (
        drawing["paired"] != digest(paired / "paired.json")
        or drawing["paired"] != hist["paired"]
        or hist["refs"] != digest(refs)
        or drawing["spec"] != digest(pred.SPEC)
        or drawing["code"] != digest(Path(pred.__file__))
        or hist["code"] != digest(Path(prior.__file__))
    ):
        raise ValueError("Changed sources")
    tag = {
        "code": digest(Path(__file__)),
        "spec": drawing["spec"],
        "refs": hist["refs"],
        "paired": drawing["paired"],
        "archives": {
            pred.STUDY: archive,
            prior.STUDY: HISTORY,
            "boundary_energy_grade": BOUNDARY,
            base.STUDY: prior.CONTROL,
            **pred.ARCHIVES,
        },
        "modules": [
            digest(Path(m.__file__))
            for m in (prior, pred, base, store, comparison, pred.height)
        ],
        "helpers": signature(
            (
                "grade_neutral_joint",
                "score_rule_recovery",
                "score_coupled_images",
                "score_stitch_vertex",
                "run_free_boundary",
                "cluster_plan_rules",
                "audit_sewn_order",
                "solve_local_seam_graph",
                "guard_cut_geometry",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    if reuse:
        old_path = root / "grade_boundary_geometry"
        cfg = old_path / "protocol.json"
        if read(cfg) != {**tag, "code": FIRST_CODE}:
            raise ValueError("Changed grading inputs or helpers")
        index = store.old.bind(old_path, FIRST_RECEIPT)
        source = digest(cfg)

    def process(i, items, sig):
        if not reuse:
            return grade(items, sig, pop[i - 1])
        row = store.old.checked(old_path, index, i)
        if (
            row.pop("source") != source
            or row.pop("input") != sig
            or row.pop("rank") != i
        ):
            raise ValueError("Changed archive pairing")
        if i <= 8 and compact(row) != compact(grade(items, sig, pop[i - 1])):
            raise ValueError("Pilot grade differs from original")
        return row

    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        process,
        tables,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        parser.add_argument(key, type=Path)
    parser.add_argument("archive")
    for key in ("full", "published", "reuse"):
        parser.add_argument("--" + key, action="store_true")
    run(**vars(parser.parse_args()))
