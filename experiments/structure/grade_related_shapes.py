"""Screen related shape predictions under the unchanged assignment and command tests."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, match, rings
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from neutral_radius import evaluate as feasibility
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import ERRORS, parse_output, reference
from score_stitch_vertex import grade
from seam_fragments import signature

from experiments.structure import cross_placement_choice as replay
from experiments.structure import evaluate_walk as base
from experiments.structure import placement_costs as costs
from experiments.structure import related_panel_shapes as model
from sewable.eval.metrics import panel_iou_cd
from sewable.gen.stitch_program import compact, expand

STUDY = model.STUDY + "/grade"
DRAW = "2debfaf56faf6f4dce41339aa38b9c5165435932848b0bed8fc654e1ce0be104"
COSTS = "6e0d202558b3c5d154ffd1d7696e3c72dbd7ba0a62e14cf4e2f3e80b5bfb8a63"
ARMS = ("direct", *model.METHODS)
FIELDS = (
    "valid",
    "changed",
    "matched",
    "complete",
    "full",
    "feasible",
    "clean",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
    "motion_um",
    "vertices",
)
GROUPS = {"all": 500, "unmatched": 10, "common": 78, "novel": 42, "unseen": 111}
METRICS = ("complete", "full", "feasible", "clean", "t1_fail", "iou_ppm", "f1_ppm")


def radius(p, obj, ops):
    result, proof = feasibility(p, expand(obj, ops))
    return result["feasible"], result["clean_at_ten"], proof


def check_entry(original, ops, edit, ref, pair, labels, unmatched):
    g = model.modified(original, edit)
    z = dict.fromkeys(FIELDS, 0)
    motion = [
        abs(np.asarray(verts) - np.asarray(original["panels"][int(i)]["verts"])).sum(1)
        for i, verts in edit.items()
    ]
    z.update(
        changed=int(bool(edit)),
        vertices=sum(int((d > 1e-7).sum()) for d in motion),
        motion_um=round(1000 * max((v.max() for v in motion), default=0)),
    )
    try:
        parse_output(compact(g), "geometry")
    except ERRORS as err:
        return z, {"reason": str(err)}
    b, tr, p = grade({"status": "ok", "geometry": g}, *pair, None)
    z.update(
        {k: b[k] for k in ("valid", "matched", "complete", "iou_ppm", "f1_ppm")},
        t1_fail=b["cut_fail"],
    )
    result = score(labels, g["stitches"], expand(g, ops), tr["correspondence"])["all"]
    if b["complete"] != result["complete"]:
        raise ValueError("Match accounting")
    z["full"] = result["full_rule"]
    proof = {"trace": tr}
    if z["full"]:
        z["feasible"], z["clean"], proof["hard"] = radius(p, g, ops)
    if unmatched:
        mapping = {u: v for u, v, _ in panel_iou_cd(p, pair[0])["matching"]["pairs"]}
        geom = model.structure(g)
        from experiments.structure.contact_obstructions import mapped

        a = rings(annotated(mapped(geom, mapping), ops=ops), False)
        b = rings(
            annotated(model.structure(json.loads(ref["geometry_text"])), truth=labels),
            False,
        )
        proof.update(perm=mapping, level=match(a, b, True))
    return z, proof


def allocation(panels, decision, cost):
    orig = cost["original"]
    rev = {v: k for k, v in cost["structure"].items()}
    names = [p["name"] for p in panels]
    conflicts = {
        tuple(sorted((i, names.index(rev[orig[n]]))))
        for i, n in enumerate(names)
        if rev[orig[n]] != n
    }
    states = {(x["i"], x["j"]): x["state"] for x in decision["pairs"]}
    counts = Counter(states.get(c, "far") for c in conflicts)
    slots = decision["slots"]
    left = {tuple(sorted([slots[i], slots[j]])) for i, j in conflicts}
    return {
        "links": len(conflicts),
        **{k: counts[k] for k in ("chosen", "far", "taken", "sparse")},
        "back": int(("left_btorso", "right_btorso") in left),
    }


def rows(root, paired, refs, ids):
    drawings = root / model.STUDY
    prior = costs.prior
    verify = prior.old.verify
    sources = verify(drawings, DRAW)
    original = verify(root / model.old.STUDY, model.DIRECT)
    earlier = verify(root / prior.STUDY, replay.GRADE)
    conflicts = verify(root / costs.STUDY, COSTS)
    for (folder, _), proto in (
        (sources, model.protocol(paired)),
        (original, model.old.stamp(paired)),
        (earlier, prior.protocol(paired, refs)),
        (conflicts, costs.protocol(paired, refs)),
    ):
        if read(folder / "protocol.json") != proto:
            raise ValueError("Changed sources")
    truth = cohort(paired, refs)
    for i in ids:
        d, g, s, c = [
            checked(*path, i) for path in (sources, original, earlier, conflicts)
        ]
        key = f"case_{i:03d}.json"
        if not d["input"] == s["input"] == c["direct"] == original[1][key]:
            raise ValueError("Unpaired evidence")
        ref = truth[i - 1]
        pair = reference(ref)
        labels = expected(*pair)
        entry = g["entry"]
        obj = entry["drawing"]["geometry"]
        ops = entry["rules"]["program"]
        scores = {}
        proofs = {}
        for m in ARMS:
            edit = {} if m == "direct" else d["changes"][m]
            if m != "direct" and not edit:
                scores[m] = scores["direct"]
                proofs[m] = proofs["direct"]
                continue
            scores[m], proofs[m] = check_entry(
                obj, ops, edit, ref, pair, labels, s["unmatched"]
            )
        z = scores["direct"]
        previous = s["scores"]["direct"]
        if (
            any(
                z[k] != previous["raw"][k]
                for k in ("matched", "complete", "t1_fail", "iou_ppm", "f1_ppm")
            )
            or z["full"] != previous["program"]["full_rule"]
        ):
            raise ValueError("Direct grade drift")
        chosen = [a for a in d["pairs"] if a["state"] == "chosen"]
        if any(2 * len(chosen) != len(edits) for edits in d["changes"].values()):
            raise ValueError("Lost edit")
        diag = {}
        if s["unmatched"]:
            diag = allocation(obj["panels"], d, c["scores"]["direct"])
            diag["free_back"] = allocation(obj["panels"], d, c["scores"]["free"])[
                "back"
            ]
        yield {
            "rank": i,
            "input": sources[1][key],
            "scores": scores,
            "proofs": proofs,
            "pairs": len(chosen),
            "diagnosis": diag,
            **{k: s[k] for k in ("group", "common", "unmatched", "novel", "unseen")},
        }


def decision(summary):
    start = summary["all", "direct"]
    flags = {}
    for m in ("separate", "joint"):
        z = summary["all", m]
        flags[m] = int(
            summary["unmatched", m]["complete"] >= 2
            and z["feasible"] > start["feasible"]
            and z["t1_fail"] <= start["t1_fail"]
            and all(z[k] >= start[k] - 2000 for k in ("iou_ppm", "f1_ppm"))
        )
    flags["advantage"] = int(
        flags["joint"]
        and summary["all", "joint"]["feasible"]
        >= max(summary["all", m]["feasible"] for m in ("separate", "shuffled")) + 2
    )
    return flags


def stage(r, m):
    z = r["scores"][m]
    proof = r["proofs"][m]
    if not z["valid"]:
        return "rejected"
    if z["complete"]:
        if not z["full"]:
            return "instruction"
        if not z["feasible"]:
            return "motion"
        return "feasible"
    if proof["level"]:
        return "edge"
    d = r["diagnosis"]
    if m == "direct":
        return "panel"
    if d["chosen"]:
        return "shape"
    if d["taken"]:
        return "taken"
    if d["sparse"]:
        return "sparse"
    return "far"


def tables(result):
    totals = {}
    pairs = []
    for tag, n in GROUPS.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Cohort drift")
        values = {}
        for m in ARMS:
            t = [r["scores"][m] for r in rows]
            z = {w: sum(x[w] for x in t) for w in FIELDS}
            z["motion_um"] = max(x["motion_um"] for x in t)
            for w in ("iou_ppm", "f1_ppm"):
                z[w] = round(z[w] / n)
            totals[tag, m] = {
                "support": tag,
                "method": m,
                "n": n,
                "pairs": sum(r["pairs"] for r in rows),
                **z,
            }
            values[m] = np.array([[x[w] for w in METRICS] for x in t])
        for m, b in (
            ("separate", "direct"),
            ("joint", "direct"),
            ("shuffled", "direct"),
            ("joint", "separate"),
            ("joint", "shuffled"),
        ):
            diff = values[m] - values[b]
            scale = np.array([1e6 if w.endswith("_ppm") else 1 for w in METRICS])
            ci = cluster([r["group"] for r in rows], diff / scale)
            for metric, col, stat in zip(METRICS, diff.T, ci, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "method": m,
                        "baseline": b,
                        "metric": metric,
                        "rise": int((col > 0).sum()),
                        "fall": int((col < 0).sum()),
                        **{
                            w: stat[w]
                            for w in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    affected = [r for r in result if r["unmatched"]]
    coverage = {
        k: sum(r["diagnosis"][k] for r in affected)
        for k in ("links", "chosen", "far", "taken", "sparse", "back", "free_back")
    }
    diagnostic = []
    for m in ARMS:
        c = Counter(stage(r, m) for r in affected)
        diagnostic.append(
            {
                "method": m,
                "n": len(affected),
                **{
                    k: c[k]
                    for k in (
                        "rejected",
                        "panel",
                        "far",
                        "sparse",
                        "taken",
                        "shape",
                        "edge",
                        "instruction",
                        "motion",
                        "feasible",
                    )
                },
            }
        )
    return {
        "related_shapes.csv": list(totals.values()),
        "related_shape_pairs.csv": pairs,
        "related_shape_failures.csv": diagnostic,
        "related_shape_coverage.csv": [coverage],
        "related_shape_gate.csv": [decision(totals)],
    }


def protocol(paired, refs):
    return {
        "code": digest(Path(__file__)),
        "draw": DRAW,
        "labels": replay.GRADE,
        "costs": COSTS,
        "model": model.protocol(paired),
        "refs": digest(refs),
        "helpers": signature(
            (
                "score_stitch_vertex",
                "neutral_radius",
                "score_rule_recovery",
                "audit_ordered_instructions",
            )
        ),
    }


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
