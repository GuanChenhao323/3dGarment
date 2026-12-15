"""Join frozen draft choices to independently sealed plans and optional drawing checks."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_bundle_graphs import STRATA
from predict_stitch_program import digest, record_json
from score_joint_runs import effect
from seam_fragments import signature
from select_by_draft import BLIND, MODES, RULES, choose
from summarize_visual_mates import interval

GRADE = "6b81e28014b3d2cc619ad0433d3162823358177730261bb8dc45b964d978c8c4"
DRAW = "f8cd30fcdf3022afe587de090d65352ff868f99529dbf471b9eb1555a2fb5828"
PLAN = ("both", "incidence", "collapsed", "exact")
CHECK = (
    "complete",
    "exact_complete",
    "full_rule",
    "verified",
    "exact_verified",
    "joint",
)


def evaluate(pred, grade, draw=None, verify=None):
    result = {}
    for mode in MODES:
        block = pred["choices"][mode]
        rows = grade["per"][mode]
        if (
            len(rows) != len(block["scores"])
            or len(rows) != len(block["shift"])
            or block["picks"] != choose(block["scores"], block["shift"])
        ):
            raise ValueError("Stale selection")
        for rule, j in [("joint", 0), *((k, block["picks"][k]) for k in RULES)]:
            key = mode + "_" + rule if rule != "joint" else "joint"
            z = rows[j]
            vals = {k: z[k] for k in PLAN}
            vals["changed"] = int(j != 0)
            if draw is not None:
                pool = draw["choices"][mode]["indices"]
                if len(pool) != len(rows) or pool[0] != 0:
                    raise ValueError("Mismatched pool")
                s = verify["per"][pool[j]]["program"]
                if (
                    s["exact_complete"] != z["exact"] * s["complete"]
                    or s["exact_verified"] != z["exact"] * s["verified"]
                ):
                    raise ValueError("Wrong plan index")
                vals.update({k: s[k] for k in CHECK})
            if key in result and result[key] != vals:
                raise ValueError("First choice differs")
            result[key] = vals
    return result


def tables(rows, down):
    scores = []
    pairs = []
    metrics = ("complete", "verified", "joint") if down else ("incidence", "exact")
    for tag in STRATA:
        subset = [x["results"] for x in rows if tag in x["tags"]]
        if not subset:
            continue
        for k, u in subset[0].items():
            totals = {f: sum(t[k][f] for t in subset) for f in u}
            scores.append(dict(support=tag, method=k, n=len(subset), **totals))
            if k == "joint":
                continue
            controls = ["joint"]
            if k.endswith("_both"):
                prefix = k.split("_")[0]
                controls.extend([prefix + "_count", prefix + "_shift"])
            for b in controls:
                d = np.array([[t[k][f] - t[b][f] for f in metrics] for t in subset])
                for f, v, ci in zip(metrics, d.T, interval(d), strict=True):
                    pairs.append(effect(tag, k, b, f, v, ci))
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(root, first, down):
    part = "first" if first else "all"
    out = root / ("vote_draw" if down else "vote_grade")
    if not root.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Home only")
    proof = {}
    src = {
        "vote": "select_by_draft",
        "grade": "grade_bundle_graphs",
        "rank": "rank_bundle_graphs",
    }
    if down:
        src.update(
            draw="draw_graph_candidates",
            verify="check_graph_candidates",
            vote_grade="score_draft_selection",
        )
    files = {}
    for key, script in src.items():
        archive = root / key
        _, files[key] = inputs(archive, "all", script)
        proof[key] = digest(archive / "all/done.json")
    if (
        digest(root / "blind/all/done.json") != BLIND
        or proof["grade"] != GRADE
        or (down and proof["draw"] != DRAW)
    ):
        raise ValueError("Wrong inputs")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "archives": proof,
            "helpers": signature(
                (
                    "select_by_draft",
                    "grade_bundle_graphs",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "draw_port_stream",
                    "check_graph_candidates",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "score_draft_selection")[1]
    rows = []
    saved = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        x = {k: checked(root / k, v, i) for k, v in files.items()}
        g = x["grade"]
        if (
            g["input"] != files["rank"][name]
            or x["rank"]["input"] != x["vote"]["input"]
        ):
            raise ValueError("Mixed predictions")
        if down and (
            x["draw"]["input"] != x["vote"]["input"]
            or x["verify"]["draw"] != files["draw"][name]
            or x["verify"]["grade"] != files["grade"][name]
        ):
            raise ValueError("Mixed drawings")
        scores = evaluate(x["vote"], g, x.get("draw"), x.get("verify"))
        if down:
            for k, v in x["vote_grade"]["results"].items():
                if any(scores[k][f] != z for f, z in v.items()):
                    raise ValueError("Selection changed between checks")
        obj = {
            "rank": i,
            "source": h,
            "tags": g["tags"],
            "inputs": {k: v[name] for k, v in files.items()},
            "results": scores,
        }
        if pilot and i <= 120 and checked(out, pilot, i) != obj:
            raise ValueError("Pilot drift")
        record_json(out / name, obj)
        saved[name] = digest(out / name)
        rows.append(obj)
    finish(out, part, saved, tables(rows, down))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--down", action="store_true")
    run(**vars(p.parse_args()))
