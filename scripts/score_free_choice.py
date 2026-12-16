"""Replay identical choices against the previously sealed single-step scores."""

import argparse
from pathlib import Path

from bound_paired_assignments import DRAW, LOOK
from check_draft_execution import EVAL
from choose_free_drawing import CANDIDATES, choose
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_free_refinement import totals
from grade_stitch_addresses import STATUS
from predict_stitch_program import digest, record_json
from seam_fragments import signature


def evaluate(row, grade):
    source = row["candidates"]
    options = {k: grade["results"][a + "_" + m] for k, (a, m) in CANDIDATES.items()}
    for k, value in options.items():
        status = source[k]["status"]
        if sum(value[f] for f in STATUS) != 1 or not (
            value[status] or (status == "ok" and value["no_match"])
        ):
            raise ValueError("Choice status drift")
        if status == "ok" and source[k]["post"] != value["own_bad"]:
            raise ValueError("Wrong solved residual")
    decisions = choose(**source)
    if row["choices"] != decisions:
        raise ValueError("Choice drift")
    picks = {"native": 0, "table": 1, **decisions}
    return {
        k: {
            "picked_table": v,
            **{f: options["table" if v else "native"][f] for f in EVAL},
        }
        for k, v in picks.items()
    }


def tables(rows):
    data = [r["results"] for r in rows]
    contrasts = []
    for r in data:
        v = {}
        for name in r:
            if name != "bound":
                v[name] = r["bound"]
                v["base_" + name] = r[name]
        contrasts.append(v)
    pairs = totals(contrasts)["pairs.csv"]
    for p in pairs:
        p["control"], p["method"] = p["method"], "bound"
    scores = []
    for key in data[0]:
        vals = {f: sum(r[key][f] for r in data) for f in data[0][key]}
        for f in ("iou_ppm", "f1_ppm"):
            vals[f] = round(vals[f] / len(data))
        scores.append(dict(support="all", method=key, n=len(data), **vals))
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(lookup, head, first):
    out = head / "choice_grade"
    src = head / "choose_free"
    if (
        not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or digest(lookup / "all/done.json") != LOOK
    ):
        raise ValueError("Wrong study")
    meta, cf = inputs(src, "all", "choose_free_drawing")
    _, lf = inputs(lookup, "all", "grade_stitch_addresses")
    if meta["draw"] != DRAW:
        raise ValueError("Wrong drawings")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "lookup": LOOK,
            "choices": digest(src / "all/done.json"),
            "indices": list(range(1, 501)),
            "helpers": signature(
                (
                    "choose_free_drawing",
                    "check_draft_execution",
                    "grade_stitch_addresses",
                    "grade_free_refinement",
                    "summarize_visual_mates",
                    "score_joint_runs",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "score_free_choice")[1]
    saved = {}
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        x = checked(src, cf, i)
        old = checked(lookup, lf, i)
        if x["input"] != old["input"]:
            raise ValueError("Mismatched draws")
        row = {
            "rank": i,
            "source": h,
            "input": cf[name],
            "grade": lf[name],
            "results": evaluate(x, old),
        }
        if pilot and i <= 8 and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("lookup", "head"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
