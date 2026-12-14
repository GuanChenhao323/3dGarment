"""Pair the frozen image controls with the original ten policies by source hash."""

import argparse
from pathlib import Path

import numpy as np
from check_planned_controls import METHODS
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from evaluate_planned_stitches import ARMS
from partition_planned_support import GROUPS
from predict_stitch_program import digest, record_json
from score_joint_runs import effect
from seam_fragments import signature
from summarize_visual_mates import interval

PAIRS = (
    ("program_predicted", "geometry_lookup"),
    *((a + "_predicted", a + "_" + m) for a in ARMS for m in ("lookup", "modal")),
)
MEANS = ("motion_um", "iou_ppm", "f1_ppm", "cd_um")
RATES = (
    "t2",
    "strict",
    "verified",
    "joint",
    "full_rule",
    "full_side",
    "iou_ppm",
    "f1_ppm",
    "gather_three",
    "other_gather_three",
)


def join(e, k, s):
    if not (
        e["rank"] == k["rank"] == s["rank"]
        and k["input"][:2] == e["input"]
        and s["input"] == e["input"][1]
        and e["tags"][:-1] == k["tags"]
        and s["tags"][:2] == k["tags"][:2]
    ):
        raise ValueError("Control alignment drift")
    results = {}
    for a in ARMS:
        owner = k["owners"].get(a, a)
        item = k["results"][owner]
        proof = item["proof"]
        if proof and e["proof"][owner]["initial"] != proof["initial"]:
            raise ValueError("Different drawing correspondence")
        if a != owner and "same" not in e["tags"]:
            raise ValueError("Unexpected alias")
        for m in METHODS:
            key = a + "_" + m
            v = e["results"][key] if m == "predicted" else item["scores"][m]
            z = item["claims"][m]
            if v["valid"] and (
                not proof
                or any(
                    v[f] != z[j]
                    for f, j in (
                        ("complete", "complete"),
                        ("matched", "all_match"),
                        ("side", "all_side"),
                        ("correct", "all_three"),
                        ("gather_side", "gather_side"),
                        ("gather_correct", "gather_three"),
                        ("full_rule", "full_rule"),
                    )
                )
            ):
                raise ValueError("Wrong commands")
            if (
                m == "modal"
                and not item["changed"]
                and v != e["results"][a + "_predicted"]
            ):
                raise ValueError("Identical commands scored differently")
            results[key] = {
                **z,
                **v,
                "known": item["known"],
                "changed": item["changed"],
            }
    if len({r["all_target"] for r in results.values()}) != 1:
        raise ValueError("Target drift")
    return {"tags": e["tags"] + s["tags"][2:], "results": results}


def effects(tag, g):
    for a, b in PAIRS:
        keys = (
            RATES
            if tag in ("all", "unseen", "other")
            else ("t2", "verified", "joint", "full_rule")
        )
        dif = np.array(
            [
                [(r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1) for k in keys]
                for r in g
            ]
        )
        for k, d, ci in zip(keys, dif.T, interval(dif), strict=True):
            v = effect(tag, a, b, k, d, ci)
            if k.endswith(("_ppm", "_three")):
                v["p_ppm"] = ""
            yield v


def tables(rows):
    scores = []
    pairs = []
    for tag in (
        "all",
        "unseen",
        *GROUPS,
        "none",
        "modal",
        "other",
        "same",
        "different",
        "absent",
    ):
        g = [r["results"] for r in rows if tag in r["tags"]]
        if not g:
            continue
        for name in g[0]:
            z = {k: sum(r[name][k] for r in g) for k in g[0][name]}
            for k in MEANS:
                z[k] = round(z[k] / len(g))
            scores.append(dict(support=tag, method=name, n=len(g), **z))
        if tag != "absent":
            pairs.extend(effects(tag, g))
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(grade, controls, support, out, first):
    part = "first" if first else "all"
    em, ef = inputs(grade, part, "evaluate_planned_stitches")
    km, kf = inputs(controls, part, "check_planned_controls")
    sm, sf = inputs(support, "all", "partition_planned_support")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and not em["small"]
        and all(em[k] == km[k] for k in ("struct", "draw", "transfer", "refs"))
        and km["struct"] == sm["struct"]
        and km["paired"] == sm["paired"]
        and km["refs"] == sm["refs"]
    ):
        raise ValueError("Source drift")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "check_planned_controls",
                    "evaluate_planned_stitches",
                    "partition_planned_support",
                    "draw_port_stream",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
            "sources": [
                digest(x / "protocol.json") for x in (grade, controls, support)
            ],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "join_planned_rules")[1]
    rows = []
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        r = join(
            *(
                checked(root, f, i)
                for root, f in ((grade, ef), (controls, kf), (support, sf))
            )
        )
        r.update(rank=i, source=stamp, input=[ef[name], kf[name], sf[name]])
        if pilot and i <= 120:
            if r != checked(out, pilot, i):
                raise ValueError("Pilot mismatch")
        else:
            record_json(out / name, r)
        rows.append(r)
        files[name] = digest(out / name)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("grade", "controls", "support", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
