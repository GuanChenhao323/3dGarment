"""Compare trained commands under consistent signed correspondence and donor tests."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import grade_layout_reader as base
from experiments.structure import incident_transfer as draw

STUDY = "incident_transfer_grade"
HISTORY = "af94de828173a0e67729f17bab6891d11c3751634c592c8f83c27e04175294d6"
ARMS = ("height", "both", *draw.ARMS)
COMPARE = (
    [(a, b) for a in draw.ARMS for b in ("height", "both")]
    + [(b + "_grid", b + "_mix") for b in draw.model.ARMS]
    + [("incident" + k, "pair" + k) for k in ("", "_mix", "_grid")]
)
ordered = base.ordered
primary = "pair_mix"


def evaluate(items, sig, ref):
    d, h, l, history = items
    height = draw.layout.HEIGHT
    if not (
        d["rank"] == h["rank"] == l["rank"] == history["rank"]
        and d["input"][height]
        == l["input"][height]
        == history["input"][height]
        == sig[height]
        and history["input"][draw.layout.STUDY] == sig[draw.layout.STUDY]
    ):
        raise ValueError("Mismatched designs")
    p = h["plans"]["height"]
    gt = ordered.structure(json.loads(ref["geometry_text"]))
    truth = ordered.expected(*ordered.reference(ref))
    annot = ordered.annotated(gt, truth=truth)
    target = (ordered.rings(annot, True), ordered.rings(annot, False))
    scores = {}
    for m, ops in {
        "height": p["operations"],
        "both": l["commands"]["both"],
        **d["commands"],
    }.items():
        r = base.base.mark(p, ops, gt, truth, target)
        if m in ("height", "both") and any(
            history["scores"][m][k] != v for k, v in r.items()
        ):
            raise ValueError("Changed reader baseline")
        scores[m] = r
    for a in draw.model.ARMS:
        x, y = [a + k for k in ("_mix", "_grid")]
        if list(map(draw.role, d["commands"][x])) != list(
            map(draw.role, d["commands"][y])
        ) or any(
            scores[x][k] != scores[y][k]
            for k in ("kind", "side", "exact_kind", "exact_side")
        ):
            raise ValueError("A numerical choice changed a role")
    return {**{k: history[k] for k in ("group", "unseen", "novel")}, "scores": scores}


def tables(rows):
    results = {}
    pairs = []
    paths = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Cohort mismatch")
        for m in ARMS:
            results[g, m] = {
                "group": g,
                "method": m,
                "designs": n,
                **{k: sum(r["scores"][m][k] for r in sub) for k in sub[0]["scores"][m]},
            }
        keys = [(m, c, k) for m, c in COMPARE for k in base.base.METRICS]
        delta = [
            [r["scores"][m][k] - r["scores"][c][k] for m, c, k in keys] for r in sub
        ]
        stats = base.base.cluster([r["group"] for r in sub], delta)
        for (m, c, k), v, t in zip(keys, zip(*delta, strict=True), stats, strict=True):
            pairs.append(
                {
                    "group": g,
                    "arm": m,
                    "control": c,
                    "metric": k,
                    "gain": v.count(1),
                    "loss": v.count(-1),
                    **{j: t[j] for j in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
        for m, c in COMPARE:
            paths.append(
                {"group": g, "arm": m, "control": c, **base.base.transitions(sub, m, c)}
            )
    h = results["all", "height"]
    b = results["all", primary]
    gate = {m: b["signed"] - results["all", m]["signed"] for m in ("height", "both")}
    gate.update(
        side=b["side"] - h["side"],
        exact=b["exact"] - h["exact"],
        novel=results["novel", primary]["signed"],
    )
    gate["draw"] = int(
        min(gate["height"], gate["both"]) >= 5
        and min(gate["side"], gate["exact"]) >= 0
        and gate["novel"] >= 1
    )
    return {
        "incident_transfer_" + k + ".csv": v
        for k, v in (
            ("scores", list(results.values())),
            ("pairs", pairs),
            ("paths", paths),
            ("gate", [gate]),
        )
    }


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / draw.STUDY / "protocol.json")
    old = read(root / base.STUDY / "protocol.json")
    if not (
        cfg["code"] == digest(Path(draw.__file__))
        and cfg["spec"] == digest(draw.SPEC)
        and old["code"] == digest(Path(base.__file__))
        and old["paired"] == digest(paired / "paired.json")
        and old["refs"] == digest(refs)
    ):
        raise ValueError("Different experiment")
    tag = {
        "code": digest(Path(__file__)),
        "paired": old["paired"],
        "refs": old["refs"],
        "spec": cfg["spec"],
        "archives": {
            draw.STUDY: receipt,
            draw.layout.HEIGHT: cfg["archives"][draw.layout.HEIGHT],
            draw.layout.STUDY: old["archives"][draw.layout.STUDY],
            base.STUDY: HISTORY,
        },
    }
    if full:
        draw.store.old.base.check(root / STUDY, "first")
    pop = ordered.cohort(paired, refs)
    draw.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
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
