"""Independently assess sealed initial coordinates and attainable emitted programs."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_request_gate import radius
from compare_vertex_transfer import inputs
from draw_forest_programs import batch
from draw_port_stream import checked
from local_shape_prior import METHODS, PLAN, SEED
from plan_conditional_links import private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import reference
from score_stitch_vertex import grade
from seam_fragments import signature
from trace_command_transfer import LABELS, SOURCES

from sewable.gen.stitch_program import expand

ARTIFACTS = (
    *SOURCES[2:],
    (
        "shape_prior_draw",
        "local_shape_prior",
        "ac47cd01da4704914a51eb836dcc906d498703655b3095a22f50cfb411cb97b6",
    ),
)
ARMS = ("free", *METHODS)
METRICS = (
    "valid",
    "complete",
    "full_side",
    "full_rule",
    "feasible",
    "cut_fail",
    "matched",
    "correct",
    "over",
    "fixed_gain",
    "fixed_loss",
    "iou_ppm",
    "f1_ppm",
    "peak_um",
    "mean_um",
)


def movement(a, b):
    if a["stitches"] != b["stitches"]:
        raise ValueError("Partner change")
    v = []
    for p, q in zip(a["panels"], b["panels"], strict=True):
        if {**p, "verts": q["verts"]} != q:
            raise ValueError("Unexpected parameter change")
        v.extend(np.abs(np.asarray(p["verts"]) - np.asarray(q["verts"])).sum(1))
    return round(float(max(v)) * 1000), round(float(np.mean(v)) * 1000)


def evaluate(d, g, v, ref):
    truth = reference(ref)
    target = expected(*truth)
    e = d["entries"][d["runs"][SEED]["original"]]
    j = e["draft"]
    base = d["drawings"][j]
    stats = {}
    proofs = {}
    anchor = None
    for k, h in {"free": base, **v["drawings"]}.items():
        z, tr, p = grade(h, *truth, anchor)
        row = dict.fromkeys(METRICS, 0)
        if p is not None:
            obj = h["geometry"]
            ops = expand(obj, e["rules"])
            a = score(target, obj["stitches"], ops, tr["correspondence"])["all"]
            if a["match"] != z["matched"] or a["complete"] != z["complete"]:
                raise ValueError("Inconsistent correspondence")
            if k == "free":
                anchor = tr
                raw = g["scores"][SEED]["raw"]
                original = g["scores"][SEED]["original"]
                if (
                    json.loads(json.dumps(tr)) != g["proofs"][j]["initial"]
                    or any(z[m] != raw[m] for m in ("matched", "complete", "over"))
                    or a["full_rule"] != original["full_rule"]
                    or a["three"] != original["hits"]
                ):
                    raise ValueError("Invalid base replay")
            r = radius(p, ops) if a["full_rule"] else None
            peak, mean = movement(base["geometry"], obj)
            row.update({m: z[m] for m in METRICS if m in z})
            row.update(
                full_side=a["full_side"],
                full_rule=a["full_rule"],
                correct=a["three"],
                feasible=int(r is not None and r <= 10.00001),
                peak_um=peak,
                mean_um=mean,
            )
            proofs[k] = {"trace": tr, "radius": r}
        else:
            proofs[k] = {"rejection": h["status"]}
        stats[k] = row
    if set(stats) != set(ARMS):
        raise ValueError("Lost arms")
    return {"scores": stats, "proofs": proofs, "support": v["support"]}


def run(root, paired, refs, first, replay):
    private(root)
    files = []
    for name, script, h in ARTIFACTS:
        folder = root / name
        m, idx = inputs(folder, "all", script)
        if (
            digest(folder / "all/done.json") != h
            or "refs" in m
            and m["refs"] != digest(refs)
            or "paired" in m
            and m["paired"] != digest(paired / "paired.json")
        ):
            raise ValueError("Changed input")
        files.append(idx)
    truth = cohort(paired, refs)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "local_shape_prior",
                "draw_forest_programs",
                "draw_port_stream",
                "score_stitch_vertex",
                "score_stitch_program",
                "score_coupled_images",
                "score_rule_recovery",
                "compare_vertex_transfer",
                "trace_command_transfer",
                "check_request_gate",
                "free_boundary_lengths",
                "solve_local_seam_graph",
                "guard_cut_geometry",
            )
        ),
        "input": [h for _, _, h in ARTIFACTS],
        "refs": digest(refs),
        "plan": digest(PLAN),
    }

    def one(i):
        keys = [f[f"case_{i:03d}.json"] for f in files]
        d, g, v = [
            checked(root / name, idx, i)
            for (name, _, _), idx in zip(ARTIFACTS, files, strict=True)
        ]
        if v["input"] != keys[0] or g["input"][0] != keys[0]:
            raise ValueError("Mixed sources")
        return {
            "input": keys,
            **{k: g[k] for k in LABELS},
            **evaluate(d, g, v, truth[i - 1]),
        }

    batch(root / "shape_prior_grade", stamp, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
