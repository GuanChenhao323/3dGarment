"""Post-hoc attribution on designs whose verified status changes when ease is executed."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_completed_pairs import ARMS, project
from draw_port_stream import checked
from grade_port_stream import evaluate
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact


def edits(stitches, codes, truth):
    lookup = {pair(*op[1:3]): op for op in truth}
    if not len(stitches) == len(codes) == len(lookup) == len(truth):
        raise ValueError("Incomplete transfer")
    plans = {k: [] for k in ("mask", "direction", "limit")}
    counts = {"wrong_type": 0, "reversed": 0, "right_side": 0, "too_large": 0}
    for stitch, code in zip(stitches, codes, strict=True):
        a, b, _ = stitch
        op = lookup[pair(a, b)]
        x = y = z = code
        if code and code[0] == "ease":
            if op[0] != "ease":
                counts["wrong_type"] += 1
                x = y = z = 0
            else:
                side = [a, b].index(op[1])
                counts["right_side" if side == code[1] else "reversed"] += 1
                counts["too_large"] += int(code[2] > op[3])
                y = ["ease", side, code[2]]
                z = ["ease", side, op[3]]
        for k, v in zip(plans, (x, y, z), strict=True):
            plans[k].append(v)
    return plans, counts


def replay(m, ref, p, d, g, h):
    a = g["scores"][m + "_pred"]
    b = h["scores"][m + "_full"]
    if a["verified"] == b["verified"]:
        return None
    k = d["owners"][m]
    drawing = d["entries"][k]["free"]
    trace = g["proof"][k]["initial"]
    if not a["complete"] or not b["complete"]:
        raise ValueError("Unmatched")
    plans, cnt = edits(drawing["geometry"]["stitches"], p["pair"][m], trace["ops"])
    if not sum(cnt[k] for k in ("wrong_type", "reversed", "right_side")):
        raise ValueError("No ease intervention")
    names = ("equal", "measured", "program")
    steps = project(drawing, dict(zip(names, plans.values(), strict=True)))
    result, detail = evaluate(
        ref,
        contour_key(*structure(json.loads(ref["geometry_text"]))),
        reference(ref),
        {"drawing": drawing, "solutions": steps},
        g["exact"][m],
    )
    if compact(detail["initial"]) != compact(trace):
        raise ValueError("Different initial mapping")
    scores = {
        "plain_ease": a,
        "predicted": b,
        **{label: result[key] for label, key in zip(plans, names, strict=True)},
    }
    return {
        "subset": "loss" if a["verified"] else "gain",
        "counts": cnt,
        "steps": steps,
        "plans": plans,
        "scores": {
            key: {
                k: v[k]
                for k in (
                    "verified",
                    "t2",
                    "t1_fail",
                    "over",
                    "stable_cut",
                    "post_complete",
                    "directed",
                    "valid",
                )
            }
            for key, v in scores.items()
        },
    }


def report(rows):
    table = []
    for m in ARMS:
        for tag in ("loss", "gain"):
            sel = [r[m] for r in rows if r[m] and r[m]["subset"] == tag]
            if not sel:
                continue
            for k in sel[0]["scores"]:
                table.append(
                    {
                        "n": len(rows),
                        "method": m,
                        "subset": tag,
                        "policy": k,
                        "cases": len(sel),
                        **{
                            j: sum(x["counts"][j] for x in sel)
                            for j in sel[0]["counts"]
                        },
                        **{
                            j: sum(x["scores"][k][j] for x in sel)
                            for j in sel[0]["scores"][k]
                        },
                    }
                )
    return {"summary.csv": table} if table else {}


def run(paired, refs, pred, draw, grade, endpoint, out, first):
    args = [
        (pred, "predict_completed_pairs"),
        (draw, "draw_completed_pairs"),
        (grade, "grade_completed_pairs"),
        (endpoint, "check_completed_pairs"),
    ]
    meta, files = zip(*(inputs(z, "all", m) for z, m in args), strict=True)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[2]["paths"] != meta[3]["paths"]
        or not meta[2]["refs"] == meta[3]["refs"] == digest(refs)
    ):
        raise ValueError("Different sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[2]["helpers"],
                **meta[3]["helpers"],
                **signature(tuple(m for _, m in args)),
            },
            "inputs": [digest(z / "all/done.json") for z, _ in args],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    sealed = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = out / f"case_{i:03d}.json"
        p, d, g, r = [checked(z, h, i) for (z, _), h in zip(args, files, strict=True)]
        if not (
            d["input"] == r["base"] == files[0][f.name]
            and g["input"] == r["input"] == files[1][f.name]
            and r["path"] == g["path"]
        ):
            raise ValueError("Changed pairing")
        row = {
            "rank": i,
            "source": stamp,
            "input": [h[f.name] for h in files],
            **{m: replay(m, ref, p, d, g, r) for m in ARMS},
        }
        record_json(f, row)
        rows.append(row)
        sealed[f.name] = digest(f)
    finish(out, "first" if first else "all", sealed, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("paired", "refs", "pred", "draw", "grade", "endpoint", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
