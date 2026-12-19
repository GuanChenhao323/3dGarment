"""Grade the margin fits against the archived Graph and Free controls."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_curve_assignment import check_frozen
from draw_port_stream import checked
from grade_curve_assignment import score
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from train_orbit_margin import ARMS
from verify_relative_outlines import tables as three_arm_tables

from sewable.gen.stitch_program import compact

SOURCES = {
    "topology": "grade_conditional_links",
    "curve_grade": "grade_curve_assignment",
    "draw": "draw_conditional_links",
    "curve_draw": "draw_curve_assignment",
    "orbit_draw": "draw_orbit_margin",
}


def grade(rows, sig, ref):
    prev = rows["curve_grade"]
    old = rows["curve_draw"]
    new = rows["orbit_draw"]
    raw = rows["draw"]
    frozen = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
    if (
        new["rules"] != old["rules"]
        or new["rules"] != frozen["rules"]
        or new["input"] != [sig["draw"], raw["input"], sig["curve_draw"]]
        or any(prev["input"][k] != sig[k] for k in ("topology", "draw", "curve_draw"))
    ):
        raise ValueError("Nonpaired inputs")
    truth = reference(ref)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    ops = expected(*truth)
    top = rows["topology"]["results"]["joint"]
    scores = {"free": prev["scores"]["free"]}
    initial = {"free": prev["raw"]["free"]}
    proofs = {}
    for k in ("graph", *ARMS):
        z = (old if k == "graph" else new)["outputs"][k]
        free = z["free"]
        item = {
            "drawing": z["closed"]["drawing"],
            "solution": z["solution"],
            "rules": new["rules"],
        }
        for entry in (free, item):
            check_frozen(entry["drawing"], frozen["drawing"])
        scores[k], initial[k], proofs[k] = score(
            item, free, ref, target, truth, ops, top
        )
        if k == "graph" and (
            scores[k] != prev["scores"][k]
            or initial[k] != prev["raw"][k]
            or json.loads(compact(proofs[k])) != prev["proof"][k]
        ):
            raise ValueError("Changed Graph grade")
    return scores, initial, proofs


def tables(rows, first):
    output = {}
    for baseline in ("graph", "free"):
        names = {"free": baseline, "individual": "flat", "relative": "adaptive"}
        mapped = [
            {
                "tags": r["tags"],
                "target": r["target"],
                "scores": {u: r["scores"][v] for u, v in names.items()},
            }
            for r in rows
        ]
        for file, items in three_arm_tables(mapped, first).items():
            for item in items:
                for f in ("method", "control"):
                    if f in item:
                        item[f] = names[item[f]]
                if baseline == "graph" or "free" in (
                    item["method"],
                    item.get("control"),
                ):
                    output.setdefault(file, []).append(item)
    initial = []
    for k in ("free", "graph", *ARMS):
        pre = [r["raw"][k] for r in rows]
        totals = {f: sum(a[f] for a in pre) for f in pre[0]}
        for f in ("iou_ppm", "f1_ppm"):
            totals[f] = round(totals[f] / len(pre))
        initial.append({"support": "all", "method": k, "n": len(pre), **totals})
    return {**output, "initial.csv": initial}


def source_part(k, first):
    return "first" if first and k == "orbit_draw" else "all"


def source_stamps(root):
    # Only the pilot is sealed when the first grades are computed. Bind the
    # full draw manifest separately by stage and every case by its own hash.
    return {k: digest(root / k / source_part(k, True) / "done.json") for k in SOURCES}


def run(paired, refs, root, first):
    private(root)
    meta, files = {}, {}
    for k, v in SOURCES.items():
        meta[k], files[k] = inputs(root / k, source_part(k, first), v)
    h = digest(paired / "paired.json")
    refhash = digest(refs)
    for key in ("curve_grade",):
        if meta[key]["paired"] != h or meta[key]["refs"] != refhash:
            raise ValueError("Changed cohort")
    info = meta["orbit_draw"]
    if not (
        info["plan"] == digest(Path("docs/orbit-training.md"))
        and info["paired"] == h
        and info["fit"] == digest(root / "orbit_fit/full/done.json")
        and info["control"] == digest(root / "curve_draw/all/done.json")
        and info["baseline"] == digest(root / "draw/all/done.json")
    ):
        raise ValueError("Stale drawings")
    out = root / "orbit_grade"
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
            "modules": meta["curve_grade"]["modules"],
            "sources": {
                k: v for k, v in source_stamps(root).items() if k != "orbit_draw"
            },
            "draw_pilot": source_stamps(root)["orbit_draw"],
        },
    )
    stamp = digest(out / "protocol.json")
    part = "first" if first else "all"
    record_json(
        out / (part + "_draw.json"),
        {"source": stamp, "draw": digest(root / "orbit_draw" / part / "done.json")},
    )
    pilot = None if first else inputs(out, "first", "grade_orbit_margin")[1]
    truth = cohort(paired, refs)
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        data = {k: checked(root / k, ff, i) for k, ff in files.items()}
        sig = {k: ff[name] for k, ff in files.items()}
        scores, raw, proof = grade(data, sig, truth[i - 1])
        prev = data["curve_grade"]
        row = json.loads(
            compact(
                {
                    "source": stamp,
                    "rank": i,
                    "input": sig,
                    "tags": prev["tags"],
                    "target": prev["target"],
                    "reason": prev["reason"],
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
