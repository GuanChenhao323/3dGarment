"""Check crossed commands and quantify recoveries previously lost at direction."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import grade_bundle_success as scoring
from experiments.structure import grade_incident_transfer as old
from experiments.structure import incident_amounts as draw

STUDY = "incident_amounts_grade"
ordered = scoring.ordered
COMPARE = [
    (a + "_layout", b)
    for a in ("pair", "incident")
    for b in (
        "height_median",
        "both_layout",
        a + "_median",
        a + "_image",
        "height_layout",
    )
] + [
    ("incident_layout", "pair_layout"),
    ("height_layout", "height_median"),
    ("both_layout", "both_median"),
]
ANCHOR = {
    "height_median": "height",
    "pair_median": "pair_mix",
    "incident_median": "incident_mix",
    "both_layout": "both",
}


def evaluate(items, sig, ref):
    d, h, g, orig = items
    if not len({v["rank"] for v in items}) == 1 or any(
        r["input"][draw.base.HEIGHT] != sig[draw.base.HEIGHT] for r in (d, g, orig)
    ):
        raise ValueError("Archive mismatch")
    p = h["plans"]["height"]
    gt = ordered.structure(json.loads(ref["geometry_text"]))
    truth = ordered.expected(*ordered.reference(ref))
    target = ordered.annotated(gt, truth=truth)
    parts = (ordered.rings(target, True), ordered.rings(target, False))
    cache = {}
    scores = {}
    for k in draw.ARMS:
        ops = d["commands"][k]
        token = json.dumps(ops)
        if token not in cache:
            cache[token] = scoring.mark(p, ops, gt, truth, parts)
        r = cache[token]
        if k in ANCHOR and r != g["scores"][ANCHOR[k]]:
            raise ValueError("Incorrect control")
        if k == "height_image" and any(
            orig["scores"]["locked"][x] != v for x, v in r.items()
        ):
            raise ValueError("Different image vote")
        scores[k] = r
    for label in draw.LABELS:
        for metric in ("kind", "side", "exact_kind", "exact_side", "role_edits"):
            if len({scores[label + "_" + s][metric] for s in draw.SOURCES}) != 1:
                raise ValueError("New direction")
    return {**{k: g[k] for k in ("group", "unseen", "novel")}, "scores": scores}


def tables(rows):
    results = {}
    paths = []
    pairs = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Different cases")
        for k in draw.ARMS:
            results[g, k] = {
                "group": g,
                "method": k,
                "designs": n,
                **{f: sum(r["scores"][k][f] for r in sub) for f in sub[0]["scores"][k]},
            }
        for a, b in COMPARE:
            paths.append(
                {"group": g, "arm": a, "control": b, **scoring.transitions(sub, a, b)}
            )
        keys = [(a, b, k) for a, b in COMPARE for k in scoring.METRICS]
        delta = [
            [r["scores"][a][k] - r["scores"][b][k] for a, b, k in keys] for r in sub
        ]
        ci = scoring.cluster([r["group"] for r in sub], delta)
        for (a, b, k), v, z in zip(keys, zip(*delta, strict=True), ci, strict=True):
            pairs.append(
                {
                    "group": g,
                    "arm": a,
                    "control": b,
                    "metric": k,
                    "gain": v.count(1),
                    "loss": v.count(-1),
                    **{k: z[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
    a, b, c = [
        results["all", k] for k in ("pair_layout", "height_median", "both_layout")
    ]
    gate = {k: a[k] - b[k] for k in ("side", "signed", "exact")}
    gate.update(
        both=a["signed"] - c["signed"], novel=results["novel", "pair_layout"]["signed"]
    )
    gate["draw"] = int(
        gate["signed"] >= 5
        and gate["both"] >= 1
        and min(gate["side"], gate["exact"]) >= 0
        and gate["novel"] >= 1
    )
    return {
        "incident_amounts_" + k + ".csv": v
        for k, v in (
            ("scores", list(results.values())),
            ("paths", paths),
            ("pairs", pairs),
            ("gate", [gate]),
        )
    }


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / draw.STUDY / "protocol.json")
    prev = read(root / old.STUDY / "protocol.json")
    if not (
        cfg["spec"] == digest(draw.SPEC)
        and cfg["code"] == digest(Path(draw.__file__))
        and cfg["paired"] == prev["paired"] == digest(paired / "paired.json")
        and prev["refs"] == digest(refs)
    ):
        raise ValueError("Different inputs")
    cohort = ordered.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "refs": prev["refs"],
        "paired": cfg["paired"],
        "archives": {
            draw.STUDY: receipt,
            draw.base.HEIGHT: cfg["archives"][draw.base.HEIGHT],
            old.STUDY: "eb6f78c6ec387762bc54d179985cefb366da083294766c16cb4e55f0fbcec2d0",
            scoring.STUDY: old.base.HISTORY,
        },
    }
    if full:
        draw.store.old.base.check(root / STUDY, "first")
    draw.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, cohort[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
