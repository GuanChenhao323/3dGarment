"""Audit a layout-conditioned image reader without changing the layout."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import grade_bundle_success as base
from experiments.structure import layout_reader as draw

STUDY = "layout_reader_grade"
ARMS = ("height", "shared", *draw.ARMS)
COMPARE = [(m, k) for m in draw.ARMS for k in ("height", "shared")] + [
    ("both", k) for k in ("label", "amount", "permuted")
]
HISTORY = "238b72a1d43816808fc741015442d844141732486efb00e00b05b49891c3c152"
ordered = base.ordered


def evaluate(items, sig, ref, s, bank):
    d, q, h, hist, limit = items
    if (
        any(x["rank"] != d["rank"] for x in items)
        or any(r["input"][draw.HEIGHT] != sig[draw.HEIGHT] for r in (d, q, hist, limit))
        or d["input"][draw.prev.STUDY] != hist["input"][draw.prev.STUDY]
        or d["input"][draw.prev.STUDY] != sig[draw.prev.STUDY]
    ):
        raise ValueError("Wrong input")
    p = h["plans"]["height"]
    shared = draw.prev.reconstruct(s, bank, p, q["rows"])["shared"]
    if [r["idx"] for r in q["rows"]] != [j for j, _ in d["labels"]]:
        raise ValueError("Address change")
    gt = ordered.structure(json.loads(ref["geometry_text"]))
    truth = ordered.expected(*ordered.reference(ref))
    annot = ordered.annotated(gt, truth=truth)
    target = (ordered.rings(annot, True), ordered.rings(annot, False))
    scores = {}
    cache = {}
    for m, ops in {
        "height": p["operations"],
        "shared": shared,
        **d["commands"],
    }.items():
        token = json.dumps(ops)
        if token not in cache:
            cache[token] = base.mark(p, ops, gt, truth, target)
        z = cache[token].copy()
        z["bundles"] = len(d["labels"])
        if m in ("height", "shared"):
            z["labels"] = hist["scores"][m]["labels"]
            if z != hist["scores"][m]:
                raise ValueError("Changed original")
        else:
            z["labels"] = sum(
                picks[draw.ARMS.index(m)] != r["orig"]
                for (_, picks), r in zip(d["labels"], q["rows"], strict=True)
            )
        for mode, fields in [
            ("sewn", ("kind", "side", "signed")),
            ("exact", ("exact_kind", "exact_side", "exact")),
        ]:
            high = limit["height"][mode][2][4]
            if any(z[k] > int(high >= j) for j, k in enumerate(fields, 2)):
                raise ValueError("Outside shared pool")
        scores[m] = z
    return {**{k: hist[k] for k in ("group", "unseen", "novel")}, "scores": scores}


def tables(rows):
    results = {}
    pairs = []
    paths = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Cohort changed")
        for m in ARMS:
            results[g, m] = {
                "group": g,
                "method": m,
                "designs": n,
                **{k: sum(r["scores"][m][k] for r in sub) for k in sub[0]["scores"][m]},
            }
        keys = [(m, c, k) for m, c in COMPARE for k in base.METRICS]
        delta = [
            [r["scores"][m][k] - r["scores"][c][k] for m, c, k in keys] for r in sub
        ]
        stats = base.cluster([r["group"] for r in sub], delta)
        for (m, c, k), v, stat in zip(
            keys, zip(*delta, strict=True), stats, strict=True
        ):
            pairs.append(
                {
                    "group": g,
                    "arm": m,
                    "control": c,
                    "metric": k,
                    "gain": v.count(1),
                    "loss": v.count(-1),
                    **{j: stat[j] for j in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
        for m, c in COMPARE:
            paths.append(
                {"group": g, "arm": m, "control": c, **base.transitions(sub, m, c)}
            )
    h = results["all", "height"]
    b = results["all", "both"]
    gate = {
        m: b["signed"] - results["all", m]["signed"]
        for m in ("height", "shared", "permuted")
    }
    gain = min(gate.values())
    gate.update(
        side=b["side"] - h["side"],
        exact=b["exact"] - h["exact"],
        novel=results["novel", "both"]["signed"],
    )
    gate["draw"] = int(
        gain >= 5 and min(gate["side"], gate["exact"]) >= 0 and gate["novel"] >= 1
    )
    return {
        "layout_reader_" + k + ".csv": v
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
    path = root / "regional_fit/all/done.json"
    if not (
        cfg["spec"] == digest(draw.SPEC)
        and cfg["code"] == digest(Path(draw.__file__))
        and old["paired"] == cfg["paired"] == digest(paired / "paired.json")
        and old["refs"] == digest(refs)
        and old["code"] == digest(Path(base.__file__))
        and digest(path) == draw.prev.old.BANK
    ):
        raise ValueError("Changed study inputs")
    model = read(path)
    s = draw.prev.old.pred.decoder(model)
    cohort = ordered.cohort(paired, refs)
    tag = {
        "spec": cfg["spec"],
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "refs": old["refs"],
        "archives": {
            draw.STUDY: receipt,
            **cfg["archives"],
            base.STUDY: HISTORY,
            base.bound.STUDY: base.CEILING,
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
        lambda i, items, sig: evaluate(items, sig, cohort[i - 1], s, model["bank"]),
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
