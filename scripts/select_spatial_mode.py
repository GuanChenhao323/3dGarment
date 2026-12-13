"""Replay an inference-only whole-design fallback, then join sealed scores."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_spatial_ratio import ALL, COMPARE, FIELDS, RAW, aggregate
from predict_stitch_program import digest, record_json
from score_joint_runs import effect
from seam_fragments import signature
from solve_shared_lengths import groups
from summarize_visual_mates import interval

BASE = ("late", "common", "local", "shift")
METHODS = (*ALL, *("snap_" + m for m in BASE))


def choose(rules, before):
    distances = []
    if len(rules) != len(before):
        raise ValueError("Mismatched addresses")
    for t, lengths in zip(rules, before, strict=True):
        if not t:
            continue
        if t[0] != "gather" or t[1] not in (0, 1) or not 1.1 <= t[2] <= 3:
            raise ValueError("Invalid instruction")
        d = lengths[t[1]] * abs(1 / 1.1 - 1 / t[2])
        if not np.isfinite(d) or d < 0:
            raise ValueError("Invalid length")
        distances.append(d)
    return bool(distances and max(distances) <= 3.0)


def select(b, v):
    before = b["drafts"]["free"].get("before", [])
    plans = {"late": b["rules"], **v["plans"]}
    if any(t and t[2] != 1.1 for t in plans["modal"]):
        raise ValueError("Nonmodal fallback")
    if any(
        [t[:2] if t else 0 for t in p] != [t[:2] if t else 0 for t in plans["modal"]]
        for p in plans.values()
    ):
        raise ValueError("Different roles")
    return {"snap_" + m: "modal" if choose(plans[m], before) else m for m in BASE}


def summary(rows):
    totals = []
    family = []
    paired = []
    for tag, g in groups(rows):
        for m in METHODS:
            scores = [r["scores"][m] for r in g]
            meta = {"support": tag, "n": len(g), "method": m}
            raw = aggregate([{k: t["raw_" + k] for k in RAW} for t in scores], RAW)
            totals.append(
                {
                    **meta,
                    **{"raw_" + k: u for k, u in raw.items()},
                    **aggregate(scores, FIELDS),
                }
            )
            for s in sorted({r["population"] for r in g}):
                subset = [r for r in g if r["population"] == s]
                family.append(
                    {
                        **meta,
                        "subset": s,
                        "cases": len(subset),
                        "fallback": sum(r["choice"].get(m) == "modal" for r in subset),
                        **{
                            k: sum(r["scores"][m][k] for r in subset)
                            for k in (
                                "verified",
                                "complete",
                                "t2",
                                "exact_verified",
                                "over",
                                "matched",
                            )
                        },
                    }
                )
        for m, b in [
            *(("snap_" + a, a) for a in BASE),
            ("snap_common", "late"),
            ("snap_local", "late"),
            ("snap_common", "modal"),
            ("snap_local", "snap_shift"),
        ]:
            delta = np.asarray(
                [
                    [
                        (r["scores"][m][k] - r["scores"][b][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in COMPARE
                    ]
                    for r in g
                ]
            )
            for k, z, ci in zip(COMPARE, delta.T, interval(delta), strict=True):
                paired.append(effect(tag, m, b, k, z, ci))
    return {"summary.csv": totals, "family.csv": family, "pairs.csv": paired}


def run(base, draw, prior, grade, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    _, bf = inputs(base, "all", "draw_panel_vectors")
    dm, df = inputs(draw, "all", "draw_spatial_ratio")
    if dm["draw"] != digest(base / "all/done.json"):
        raise ValueError("Different generation")
    n = 8 if first else 500
    choices = {}
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        b, v = checked(base, bf, i), checked(draw, df, i)
        if v["input"] != bf[name]:
            raise ValueError("Different case")
        choices[i] = select(b, v)
    # Only after all choices are made can any score enter the computation.
    _, pf = inputs(prior, "all", "grade_panel_vectors")
    gm, gf = inputs(grade, "all", "grade_spatial_ratio")
    if gm["prior"] != digest(prior / "all/done.json") or gm["pred"] != digest(
        draw / "protocol.json"
    ):
        raise ValueError("Grade mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**gm["helpers"], **signature(("grade_spatial_ratio",))},
            "archives": [
                digest(f / "all/done.json") for f in (base, draw, prior, grade)
            ],
            "radius": 3,
            "ratio": 1.1,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, choice in choices.items():
        f = out / f"case_{i:03d}.json"
        r = checked(grade, gf, i)
        if r["input"] != df[f.name] or r["base"] != pf[f.name]:
            raise ValueError("Changed score")
        scores = r["scores"]
        transitions = {}
        for m in ("common", "local"):
            if scores[m]["verified"] != scores["late"]["verified"]:
                old = checked(prior, pf, i)["proof"]["late"]["initial"]
                new = r["proof"][m]["initial"]
                transitions[m] = {
                    "same": old["correspondence"] == new["correspondence"]
                    and old["ops"] == new["ops"]
                }
        row = {
            "rank": i,
            "source": stamp,
            "input": gf[f.name],
            "choice": choice,
            "population": r["population"],
            "unseen": r["unseen"],
            "transitions": transitions,
            "scores": {**scores, **{m: scores[b] for m, b in choice.items()}},
        }
        record_json(f, row)
        files[f.name] = digest(f)
        rows.append(row)
    finish(out, "first" if first else "all", files, summary(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "draw", "prior", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
