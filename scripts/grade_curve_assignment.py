"""Grade the blind curved-outline fits and track the original incident conflicts."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_curve_assignment import check_frozen
from draw_port_stream import checked
from grade_conditional_links import STRATA
from grade_port_stream import RULES, evaluate
from grade_simultaneous import FIELDS, self_check
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from trace_plan_rules import outcome
from train_curve_assignment import MODES
from verify_conditional_links import SELF
from verify_relative_outlines import tables as three_arm_tables

from sewable.gen.stitch_program import compact

SOURCES = {
    "draw": "draw_conditional_links",
    "curve_draw": "draw_curve_assignment",
    "verify_outlines": "verify_relative_outlines",
    "topology": "grade_conditional_links",
    "panel_swaps": "check_panel_swaps",
    "grade_outlines": "grade_relative_outlines",
}
ARMS = ("free", *MODES)


def score(item, free, ref, target, truth, truth_ops, top):
    drawing = item["drawing"]
    is_ok = drawing["status"] == "ok"
    actual = int(is_ok and contour_key(*structure(drawing["geometry"])) == target)
    if is_ok and actual != top["exact"]:
        raise ValueError("Changed graph")
    scores, proof = evaluate(
        ref,
        target,
        truth,
        {"drawing": drawing, "solutions": dict.fromkeys(RULES, item["solution"])},
        actual,
    )
    quality = {k: scores["program"][k] for k in FIELDS}
    check = self_check(item, free, None)
    quality.update({k: check[k] for k in SELF})
    audit = outcome(truth_ops, item, proof["initial"], quality, top, None)
    quality.update({k: v for k, v in audit.items() if not k.startswith("fixed_")})
    return quality, scores["raw"], proof


def grade(rows, sig, ref):
    base = rows["draw"]
    block = base["drawings"][base["owners"]["joint"]]
    frozen = block["entries"]["separate"]
    new = rows["curve_draw"]
    prev = rows["verify_outlines"]
    earliest = rows["grade_outlines"]
    reasons = rows["panel_swaps"]
    if not (
        new["rules"] == frozen["rules"]
        and new["input"] == [sig["draw"], base["input"]]
        and all(
            prev["input"][k] == sig[k] for k in ("draw", "grade_outlines", "topology")
        )
        and all(reasons["input"][k] == sig[k] for k in ("draw", "grade_outlines"))
        and reasons["tags"] == earliest["tags"] == prev["tags"]
    ):
        raise ValueError("Changed input")
    top = rows["topology"]["results"]["joint"]
    truth = reference(ref)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    ops = expected(*truth)
    results, raw, proofs = {}, {}, {}
    for k in ARMS:
        if k == "free":
            item, free = frozen, block["free"]
        else:
            x = new["outputs"][k]
            free = x["free"]
            item = {
                "drawing": x["closed"]["drawing"],
                "solution": x["solution"],
                "rules": new["rules"],
            }
            check_frozen(free["drawing"], frozen["drawing"])
            check_frozen(item["drawing"], frozen["drawing"])
        z, before, p = score(item, free, ref, target, truth, ops, top)
        if k == "free":
            if (
                z != prev["scores"]["free"]
                or json.loads(compact(p["initial"])) != earliest["proof"]["free"]
                or any(
                    before[f] != v
                    for f, v in earliest["results"]["free"].items()
                    if f in before
                )
            ):
                raise ValueError("Cannot replay baseline")
            proofs[k] = {"archive": "free"}
        else:
            proofs[k] = p
        results[k] = z
        raw[k] = before
    return results, raw, proofs


def tables(rows, first):
    # The earlier fixed three-arm table builder uses positional identifiers.
    # Adapt those identifiers only in memory and invert them for every public row.
    names = {"free": "free", "individual": "shape", "relative": "graph"}
    mapped = [
        {
            "tags": r["tags"],
            "target": r["target"],
            "scores": {u: r["scores"][v] for u, v in names.items()},
        }
        for r in rows
    ]
    tables = three_arm_tables(mapped, first)
    for items in tables.values():
        for item in items:
            for f in ("method", "control"):
                if f in item:
                    item[f] = names[item[f]]
    initial = []
    transitions = []
    for tag in STRATA:
        group = [r for r in rows if tag in r["tags"]]
        if not group:
            continue
        for m in ARMS:
            pre = [r["raw"][m] for r in group]
            totals = {k: sum(a[k] for a in pre) for k in pre[0]}
            for k in ("iou_ppm", "f1_ppm"):
                totals[k] = round(totals[k] / len(group))
            initial.append(dict(support=tag, method=m, n=len(group), **totals))
            for reason in ("wrong", "complete", "panel", "edge", "tied", "limited"):
                part = [r for r in group if r["reason"] == reason]
                transitions.append(
                    dict(
                        support=tag,
                        method=m,
                        metric=reason,
                        n=len(part),
                        initial=sum(r["raw"][m]["complete"] for r in part),
                        **{
                            k: sum(r["scores"][m][k] for r in part)
                            for k in ("complete", "verified", "joint")
                        },
                    )
                )
    return {**tables, "initial.csv": initial, "transitions.csv": transitions}


def run(paired, refs, root, first):
    private(root)
    meta, files = {}, {}
    for k, v in SOURCES.items():
        meta[k], files[k] = inputs(root / k, "all", v)
    h = digest(paired / "paired.json")
    refhash = digest(refs)
    for key in ("verify_outlines", "panel_swaps", "grade_outlines"):
        if meta[key]["paired"] != h or meta[key]["refs"] != refhash:
            raise ValueError("Changed cohort")
    info = meta["curve_draw"]
    if not (
        info["plan"] == digest(Path("docs/curve-assignment-training.md"))
        and info["paired"] == h
        and info["fit"] == digest(root / "curve_assignment_v2/full/done.json")
        and info["baseline"] == digest(root / "draw/all/done.json")
    ):
        raise ValueError("Stale drawings")
    out = root / "curve_grade"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": h,
            "refs": refhash,
            "plan": info["plan"],
            "helpers": {
                **{k: v for m in meta.values() for k, v in m["helpers"].items()},
                **signature(tuple(SOURCES.values())),
            },
            "modules": meta["verify_outlines"]["modules"],
            "sources": {k: digest(root / k / "all/done.json") for k in SOURCES},
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_curve_assignment")[1]
    truth = cohort(paired, refs)
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        data = {k: checked(root / k, ff, i) for k, ff in files.items()}
        sig = {k: ff[name] for k, ff in files.items()}
        scores, raw, proof = grade(data, sig, truth[i - 1])
        prev = data["verify_outlines"]
        row = json.loads(
            compact(
                {
                    "source": stamp,
                    "rank": i,
                    "input": sig,
                    "tags": prev["tags"],
                    "target": prev["target"],
                    "reason": data["panel_swaps"]["reason"],
                    "scores": scores,
                    "raw": raw,
                    "proof": proof,
                }
            )
        )
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        rows.append(row)
        saved[name] = digest(out / name)
        if i % 25 == 0:
            print("checked", i, flush=True)
    finish(out, "first" if first else "all", saved, tables(rows, first))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
