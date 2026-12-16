"""Is the maximum-residual selector using the semantics of its own instructions?"""

import argparse
from pathlib import Path

from bound_paired_assignments import DRAW, LOOK
from choose_free_drawing import CANDIDATES
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_free_choice import tables
from score_stitch_program import parse_output
from seam_fragments import signature
from select_by_draft import predictions
from solve_local_seam_graph import residual

NAMES = ("maximum", "plain_max", "lookup_max")


def choose(row, x, text, i):
    costs = {}
    for k, (a, method) in CANDIDATES.items():
        old = row["candidates"][k]
        if old["status"] != "ok":
            continue
        p = parse_output(text[a][i - 1], a)[0]
        options = x["drawings"][a]["variants"]
        costs[k] = {}
        for name, m in zip(NAMES, (method, "equal", "procedure"), strict=True):
            v = options[m]
            if "owner" in v:
                v = options[v["owner"]]
            if v["status"] != "ok":
                raise ValueError("Unavailable comparator")
            costs[k][name] = max(
                (residual(p, op) for op in v["operations"]), default=0.0
            )
        if old["maximum"] != costs[k]["maximum"]:
            raise ValueError("Primary drift")
    result = {
        n: int(
            "table" in costs
            and ("native" not in costs or costs["table"][n] < costs["native"][n])
        )
        for n in NAMES
    }
    if result["maximum"] != row["choices"]["maximum"]:
        raise ValueError("Choices drift")
    return result, costs


def run(validation, draw, head, first, lookup=None):
    scoring = lookup is not None
    src = head / "choose_free"
    out = head / ("review_choice" if scoring else "review_blind")
    if (
        not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or digest(draw / "all/done.json") != DRAW
    ):
        raise ValueError("Wrong cohort")
    _, cf = inputs(src, "all", "choose_free_drawing")
    proof = {
        "code": digest(Path(__file__)),
        "source": digest(src / "all/done.json"),
        "draw": DRAW,
        "indices": list(range(1, 501)),
        "helpers": signature(
            (
                "choose_free_drawing",
                "score_free_choice",
                "grade_free_refinement",
                "select_by_draft",
                "score_stitch_program",
                "repair_rectangular_panels",
                "summarize_visual_mates",
                "score_joint_runs",
            )
        ),
    }
    if scoring:
        if digest(lookup / "all/done.json") != LOOK:
            raise ValueError("Changed lookup")
        bm, bf = inputs(head / "review_blind", "all", "review_max_choice")
        gm, gf = inputs(head / "choice_grade", "all", "score_free_choice")
        if bm != proof or gm["choices"] != proof["source"] or gm["lookup"] != LOOK:
            raise ValueError("Cohort drift")
        proof.update(
            blind=digest(head / "review_blind/all/done.json"),
            grade=digest(head / "choice_grade/all/done.json"),
        )
    else:
        _, df = inputs(draw, "all", "project_stitch_addresses")
        _, text = predictions(validation)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", proof)
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "review_max_choice")[1]
    saved = {}
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        r = checked(src, cf, i)
        row = {"rank": i, "source": stamp, "input": cf[name]}
        if scoring:
            z = checked(head / "review_blind", bf, i)
            grade = checked(head / "choice_grade", gf, i)
            if z["input"] != cf[name] or grade["input"] != cf[name]:
                raise ValueError("Mixed choices")
            g = grade["results"]
            scores = {
                k: g["table" if v else "native"] for k, v in z["decisions"].items()
            }
            if scores["maximum"] != g["maximum"]:
                raise ValueError("Primary replay drift")
            row.update(
                results={**scores, "fallback": g["fallback"], "post": g["post"]},
                blind=bf[name],
                grade=gf[name],
            )
            # Reuse the paired comparison routine with maximum as the reference policy.
            rows.append(
                {
                    "results": {
                        ("bound" if k == "maximum" else k): v
                        for k, v in row["results"].items()
                    }
                }
            )
        else:
            if df[name] != r["input"]:
                raise ValueError("Mixed drawing")
            row["decisions"], row["costs"] = choose(r, checked(draw, df, i), text, i)
        if pilot and i <= 8 and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    if scoring:
        extra = tables(rows)
        for group in extra.values():
            for r in group:
                if r["method"] == "bound":
                    r["method"] = "maximum"
        finish(out, "first" if first else "all", saved, extra)
    else:
        finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "draw", "head"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--lookup", type=Path)
    run(**vars(p.parse_args()))
