"""Evaluate sealed state choices on all 14 selected designs, including fallbacks."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_closure_choice import ARMS, load_records, measure, parse
from draw_port_stream import checked
from grade_curve_assignment import score
from grade_stitch_vertex import sealed
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact, expand


def evaluate(draw, early, orig, replay, ref):
    item = replay["methods"]["all"]
    if item["rules"] != draw["rules"]:
        raise ValueError("Changed requests")
    truth = reference(ref)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    req = expected(*truth)
    before = orig["closed"]["drawing"]
    base = parse(before)
    ops = expand(before["geometry"], draw["rules"])
    arms = {}
    for m in ARMS:
        g = draw["arms"][m]
        if measure(base, g["drawing"], g["solution"], ops) != g["stats"]:
            raise ValueError("Motion changed")
        z, raw, proof = score(
            {
                "drawing": g["drawing"],
                "solution": g["solution"],
                "rules": draw["rules"],
            },
            orig["free"],
            ref,
            target,
            truth,
            req,
            item["score"],
        )
        proof = json.loads(compact(proof))
        same = int(
            proof["initial"]["correspondence"]
            == item["proof"]["initial"]["correspondence"]
        )
        retain = int(z["verified"] and same and z["self_pass"])
        if z["t1_fail"] != g["stats"]["cut"] or z["final_bad"] != g["stats"]["bad"]:
            raise ValueError("Inconsistent reconstruction")
        if m in ("late", "early"):
            old = early if m == "early" else item
            if (
                z != old["score"]
                or retain != early[m]["retained"]
                or same != early[m]["same"]
            ):
                raise ValueError("Changed baseline grade")
        arms[m] = {
            "score": z,
            "raw": raw,
            "proof": proof,
            "motion": g["stats"],
            "status": g["status"],
            "same": same,
            "retained": retain,
            "mixed": int(
                len(set(g.get("decision", {}).get("choice", {}).values())) > 1
            ),
        }
    return {"blocked": early["blocked"], "arms": arms}


def tables(rows):
    summary = []
    pairs = []
    for tag in ("all", "blocked", "others"):
        group = [
            r["arms"]
            for r in rows
            if tag == "all" or r["blocked"] == int(tag == "blocked")
        ]
        if not group:
            continue
        n = len(group)
        for m in ARMS:
            part = [x[m] for x in group]
            peaks = [p["motion"]["peak"] for p in part]

            def total(field, items=part):
                return sum(z["score"][field] for z in items)

            summary.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    "fallback": sum(
                        z["status"] not in ("ok", "baseline") for z in part
                    ),
                    "mixed": sum(z["mixed"] for z in part),
                    **{
                        k: total(k)
                        for k in (
                            "valid",
                            "t2",
                            "complete",
                            "t1_fail",
                            "self_pass",
                            "verified",
                            "joint",
                            "over",
                            "fixed",
                            "harmed",
                        )
                    },
                    **{k: sum(x[k] for x in part) for k in ("same", "retained")},
                    **{k: round(total(k) / n) for k in ("iou_ppm", "f1_ppm")},
                    "mean_um": round(1000 * sum(p["motion"]["mean"] for p in part) / n),
                    "avg_peak_um": round(1000 * sum(peaks) / n),
                    "peak_um": round(1000 * max(peaks)),
                    **{
                        "le" + str(c): sum(v <= c + 1e-5 for v in peaks)
                        for c in (10, 20, 30)
                    },
                }
            )
        for method, control in (
            ("local", "uniform"),
            ("local", "early"),
            ("uniform", "early"),
            ("local", "late"),
            ("uniform", "late"),
        ):
            cases = [(x[method], x[control]) for x in group]
            pairs.append(
                {
                    "support": tag,
                    "method": method,
                    "control": control,
                    "n": n,
                    "gain": sum(a["retained"] > b["retained"] for a, b in cases),
                    "loss": sum(a["retained"] < b["retained"] for a, b in cases),
                    "both": sum(a["retained"] and b["retained"] for a, b in cases),
                    "same_gain": sum(a["same"] > b["same"] for a, b in cases),
                    "same_loss": sum(a["same"] < b["same"] for a, b in cases),
                    "less_motion": sum(
                        a["motion"]["mean"] < b["motion"]["mean"] - 1e-5
                        for a, b in cases
                    ),
                    "more_motion": sum(
                        a["motion"]["mean"] > b["motion"]["mean"] + 1e-5
                        for a, b in cases
                    ),
                }
            )
    return {"cchoice_scores.csv": summary, "cchoice_pairs.csv": pairs}


def run(root, paired, refs, first, published):
    private(root)
    versions, order = load_records(root)
    meta, files = inputs(root / "choice_draw", "all", "draw_closure_choice")
    validation, _ = inputs(root / "orbit_grade", "all", "grade_orbit_margin")
    if (
        meta["chosen"] != order
        or validation["paired"] != digest(paired / "paired.json")
        or validation["refs"] != digest(refs)
        or meta["plan"] != digest(Path("docs/closure-choice.md"))
        or meta["sources"] != {k: digest(root / k / "all/done.json") for k in versions}
    ):
        raise ValueError("Study inputs")
    source = {
        "code": digest(Path(__file__)),
        "plan": meta["plan"],
        "paired": validation["paired"],
        "refs": validation["refs"],
        "draw": digest(root / "choice_draw/all/done.json"),
        "helpers": {
            **validation["helpers"],
            **meta["helpers"],
            **signature(("draw_closure_choice", "grade_curve_assignment")),
        },
    }
    dest = root / "choice_grade"
    if published:
        stamp, archive = inputs(dest, "all", "grade_closure_choice")
        if stamp != source:
            raise ValueError("Evaluation drift")
    else:
        dest.mkdir(exist_ok=True)
        record_json(dest / "protocol.json", source)
    h = digest(dest / "protocol.json")
    pilot = None if first else sealed(dest, "first")
    truth = cohort(paired, refs)
    rows = []
    saved = {}
    for j, i in enumerate(order[:2] if first else order, 1):
        f = f"case_{i:03d}.json"
        drawing = checked(root / "choice_draw", files, i)
        if drawing["input"] != {k: v[f] for k, v in versions.items()}:
            raise ValueError("Wrong sealed input")
        old, late, early = [checked(root / k, v, i) for k, v in versions.items()]
        result = evaluate(
            drawing, early, old["outputs"]["adaptive"], late, truth[i - 1]
        )
        row = json.loads(compact({"source": h, "rank": i, "input": files[f], **result}))
        if pilot and i in order[:2] and checked(dest, pilot, i) != row:
            raise ValueError("Pilot changed")
        if published:
            if checked(dest, archive, i) != row:
                raise ValueError("Grade changed")
        else:
            record_json(dest / f, row)
        rows.append(row)
        saved[f] = digest(dest / f)
        print(j, flush=True)
    if not first and sum(r["blocked"] for r in rows) != 8:
        raise ValueError("Wrong subgroup")
    part = "first" if first else "all"
    rep = tables(rows)
    if not published:
        finish(dest, part, saved.copy(), rep)
    for name, data in rep.items():
        file = dest / part / name
        if file.read_bytes() != render(data) or (
            published and Path("reports", name).read_bytes() != file.read_bytes()
        ):
            raise ValueError("Publication drift")
        saved[part + "/" + name] = digest(file)
        print(name, digest(file))
    if sealed(dest, part) != saved:
        raise ValueError("Changed manifest")
    print(digest(dest / part / "done.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        ap.add_argument(k, type=Path)
    flags = ap.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
