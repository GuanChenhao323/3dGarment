"""Measure list support and actual image-only choices separately on the same designs."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_degree_selection as prior
from experiments.structure import predict_edit_margin as gen

old = prior.grade.old
METRICS = prior.METRICS
STUDY = "edit_margin_grade"
HISTORY = "c271f9c3b8b92a98ac972c37d9b4a306ec3363c2e83d43566666fa5e44b5df74"
ARMS = ("height", "seven", "sum_list", "margin_list", "sum", "margin")
PAIRS = (
    ("margin_list", "sum_list"),
    ("margin", "sum"),
    ("margin", "height"),
    ("sum", "height"),
)


def assess(items, sig, ref):
    row, hist, pick = items
    key = gen.sel.STUDY
    if (
        row["input"][key] != sig[key]
        or hist["input"][key] != sig[key]
        or row["input"][gen.pred.prior.STUDY] != pick["input"][gen.pred.prior.STUDY]
    ):
        raise ValueError("Different source images")
    target = old.old.structure(json.loads(ref["geometry_text"]))
    truth = old.expected(*old.reference(ref))
    out = {"height": hist["outputs"]["height"], "seven": hist["outputs"]["union"]}
    stats = {}
    scores = {}
    for k in gen.ARMS:
        block = row["plans"][k]
        entries = block["entries"]
        j = block["chosen"]
        if j != max(range(len(entries)), key=lambda i: entries[i]["vote"]):
            raise ValueError("Changed choice")
        g = [old.grade(p, target, truth) for p in entries]
        if (
            g[0] != out["height"]
            or entries[0]["changes"]
            or any(p["changes"] <= 0 for p in entries[1:])
        ):
            raise ValueError("Historical plan drift")
        scores[k] = g
        out[k] = g[j]
        out[k + "_list"] = {
            m: (min if m == "failed" else max)(v[m] for v in g) for m in METRICS
        }
        stats[k] = {
            "size": len(g),
            "calls": block["calls"],
            "stop": block["stop"],
            "pick": j,
            "edits": sum(p["changes"] for p in entries),
            "counts": len({len(p["stitches"]) for p in entries}),
            "invalid": sum(p["failed"] for p in g),
        }
    return {
        **{k: hist[k] for k in ("group", "unseen", "novel")},
        "missing": int(hist["novel"] and not out["seven"]["stitches"]),
        "outputs": out,
        "stats": stats,
        "scores": scores,
    }


def decision(t, novelty):
    a, b = t["novel", "margin_list"], t["novel", "sum_list"]
    proceed = int(
        a["incidence"] >= b["incidence"] + 2
        and novelty["novel", "margin_list"]["oriented"] >= 1
        and t["all", "margin_list"]["oriented"] >= t["all", "sum_list"]["oriented"] - 5
    )
    rows = []
    for k in gen.ARMS:
        v = t["novel", k]
        full = t["all", k]
        cover = t["novel", k + "_list"]
        rows.append(
            {
                "arm": k,
                "selection": int(k == "margin" and proceed),
                "draw": int(
                    v["incidence"] >= 10
                    and v["oriented"] >= 6
                    and full["oriented"] >= 318
                    and not full["failed"]
                ),
                "no_count": cover["n"] - cover["stitches"],
                "no_graph": cover["stitches"] - cover["incidence"],
                "missed": cover["incidence"] - v["incidence"],
            }
        )
    return rows


def tables(rows):
    totals = {}
    extra = {}
    pairs = []
    work = []
    for g, n in {**old.SUPPORT, "missing": 26}.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Cohort")
        for k in ARMS:
            meta = {"group": g, "arm": k, "n": n}
            totals[g, k] = {
                **meta,
                **{m: sum(r["outputs"][k][m] for r in seq) for m in METRICS},
            }
            if k not in ("height", "seven"):
                extra[g, k] = {
                    **meta,
                    **{
                        m: sum(
                            r["outputs"][k][m] and not r["outputs"]["seven"][m]
                            for r in seq
                        )
                        for m in METRICS
                        if m != "failed"
                    },
                }
        for k in gen.ARMS:
            stats = [z["stats"][k] for z in seq]
            work.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    **{
                        m: sum(r[m] for r in stats)
                        for m in ("size", "counts", "edits", "calls", "invalid")
                    },
                    **{
                        m: sum(r["stop"] == m for r in stats)
                        for m in ("width", "exhausted", "node_limit", "iterations")
                    },
                    "switched": sum(r["pick"] != 0 for r in stats),
                }
            )
        for a, b in PAIRS:
            diff = [
                [r["outputs"][a][m] - r["outputs"][b][m] for m in METRICS] for r in seq
            ]
            pairs.extend(
                {"group": g, "arm": a, "control": b, **p}
                for p in prior.grade.intervals(seq, METRICS, diff)
            )
    return {
        "edit_margin_" + k + ".csv": v
        for k, v in (
            ("scores", list(totals.values())),
            ("extra", list(extra.values())),
            ("pairs", pairs),
            ("work", work),
            ("gate", decision(totals, extra)),
        )
    }


def run(root, paired, refs, archive, full, published):
    info = read(root / gen.STUDY / "protocol.json")
    cfg = read(root / prior.STUDY / "protocol.json")
    base = read(root / prior.grade.STUDY / "protocol.json")
    if (
        info["code"] != digest(Path(gen.__file__))
        or info["spec"] != digest(gen.SPEC)
        or cfg["code"] != digest(Path(prior.__file__))
        or not info["paired"]
        == cfg["paired"]
        == base["paired"]
        == digest(paired / "paired.json")
        or base["refs"] != digest(refs)
    ):
        raise ValueError("Protocol drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": info["spec"],
        "paired": info["paired"],
        "refs": base["refs"],
        "archives": {
            gen.STUDY: archive,
            prior.STUDY: HISTORY,
            gen.sel.STUDY: gen.SELECTION,
        },
        "modules": [
            digest(Path(q.__file__)) for q in (gen, gen.store, old, prior, prior.grade)
        ],
        "helpers": signature(
            (
                "cluster_plan_rules",
                "grade_typed_links",
                "grade_conditional_links",
                "score_stitch_program",
                "score_rule_recovery",
                "audit_sewn_order",
            )
        ),
    }
    if full:
        gen.store.old.base.check(root / STUDY, "first")
    pop = old.old.cohort(paired, refs)
    gen.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: assess(items, sig, pop[i - 1]),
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
