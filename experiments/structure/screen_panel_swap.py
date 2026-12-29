"""Evaluate autonomous raw outlines using the frozen spatial correspondence, before projection."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draw_panel_swap as draw
from experiments.structure.grade_supervision import paired as intervals
from sewable.gen.stitch_program import expand

STUDY = "panel_swap_screen"
BASE = "839370e8531671c83968e8756db59c8c8c545dc6ba7289c0f6ca55242b1edcc4"
store = draw.store
audit = draw.audit
MODES = ("coupled", *draw.train.MODES)
CONTRASTS = (("swap", "point"), ("swap", "coupled"), ("point", "coupled"))
FIELDS = (
    "valid",
    "complete",
    "matched",
    "over",
    "full_rule",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)
SUPPORT = {"all": 500, "unseen": 111, "novel": 42}


def single(d, codes, gt):
    if d["status"] != "ok":
        return dict.fromkeys(FIELDS, 0), {"failure": d["status"]}
    z, t, _ = audit.initial(d, *gt, None)
    obj = d["geometry"]
    u = audit.score(
        audit.expected(*gt), obj["stitches"], expand(obj, codes), t["correspondence"]
    )["all"]
    if u["match"] != z["matched"] or u["complete"] != z["complete"]:
        raise ValueError("Different rule correspondence")
    z.update(full_rule=u["full_rule"], t1_fail=z["cut_fail"])
    return {k: z[k] for k in FIELDS}, t


def evaluate(i, items, sig, ref):
    row, hist, corner = items
    if (
        hist["input"]["corner_draw"] != sig["corner_draw"]
        or row["input"]["corner_draw"] != sig["corner_draw"]
    ):
        raise ValueError("Different base")
    auto = draw.entry(corner, "coupled_image")
    if auto["rules"]["image"] != row["operations"]:
        raise ValueError("Different commands")
    gt = audit.reference(ref)
    z = hist["scores"]["coupled_image"]["raw"]
    scores = {"coupled": {k: z[k] for k in FIELDS}}
    if (
        i <= 8
        and single(auto["drawing"], row["operations"], gt)[0] != scores["coupled"]
    ):
        raise ValueError("Control replay drift")
    proof = {}
    for m in draw.train.MODES:
        scores[m], proof[m] = single(
            row["drawings"][m]["drawing"], row["operations"], gt
        )
    return {
        **{k: hist[k] for k in ("group", "novel", "unseen", "exact")},
        "scores": scores,
        "proof": proof,
    }


def gate(u, v):
    if u["n"] != v["n"]:
        raise ValueError("Population")
    flags = {
        "gain": int(u["complete"] >= v["complete"] + 5),
        "cuts": int(u["t1_fail"] <= v["t1_fail"]),
        "fidelity": int(
            all(
                u[k + "_sum"] >= v[k + "_sum"] - 2000 * u["n"]
                for k in ("iou_ppm", "f1_ppm")
            )
        ),
    }
    return {**flags, "expand": int(all(flags.values()))}


def tables(rows):
    totals = {}
    pairs = []
    for g, n in SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Changed cohort")
        for m in MODES:
            vals = [r["scores"][m] for r in seq]
            z = {k: sum(r[k] for r in vals) for k in FIELDS}
            for k in ("iou_ppm", "f1_ppm"):
                z[k + "_sum"] = z[k]
                z[k] = round(z[k] / n)
            totals[g, m] = {"group": g, "arm": m, "n": n, **z}
        for a, b in CONTRASTS:
            diff = [
                [r["scores"][a][k] - r["scores"][b][k] for k in FIELDS] for r in seq
            ]
            pairs.extend(
                {"group": g, "arm": a, "control": b, **p}
                for p in intervals(seq, FIELDS, diff)
            )
    flags = [
        {"arm": a, "control": b, **gate(totals["all", a], totals["all", b])}
        for a, b in CONTRASTS
    ]
    return {
        "panel_swap_screen.csv": list(totals.values()),
        "panel_swap_pairs.csv": pairs,
        "panel_swap_gate.csv": flags,
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / draw.STUDY / "protocol.json")
    hist = read(root / "corner_grade" / "protocol.json")
    if (
        cfg["code"] != digest(Path(draw.__file__))
        or cfg["spec"] != digest(draw.SPEC)
        or hist["paired"] != cfg["paired"]
        or cfg["paired"] != digest(paired / "paired.json")
        or hist["refs"] != digest(refs)
        or hist["archives"]["corner_draw"] != draw.ARCHIVES["corner_draw"]
    ):
        raise ValueError("Cohort drift")
    tag = {
        "archives": {
            draw.STUDY: archive,
            "corner_grade": BASE,
            "corner_draw": draw.ARCHIVES["corner_draw"],
        },
        "paired": cfg["paired"],
        "spec": cfg["spec"],
        "code": digest(Path(__file__)),
        "refs": hist["refs"],
        "helpers": signature(
            (
                "score_stitch_vertex",
                "score_rule_recovery",
                "grade_neutral_joint",
                "cluster_plan_rules",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(i, items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
