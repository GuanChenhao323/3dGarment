"""Independent rank checks, complete boundaries and reference-only support witnesses."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_sewn_order import levels
from cluster_plan_rules import cluster
from header_coverage import PLANS
from predict_stitch_program import digest, read
from scipy.optimize import linear_sum_assignment
from seam_fragments import signature
from stitch_topology import contour_key

from experiments.structure import audit_position_support as support
from experiments.structure import band_count_shortlist as short
from experiments.structure import rank_mask_energy as pred

base = short.base
store = pred.store
STUDY = "grade_rank_mask_energy_v2"
BANK = "17d112de063bc2874e601b766769233029c65a710abb6fbc0127d2bce5b17347"
SOURCES = {
    pred.STUDY: "f1785d913ee2fc65615719ac13d6d6683bcfde97d0240350602c13bbcc85bd46",
    pred.prior.base.STUDY: pred.prior.CONTROL,
    "degree_selection_grade": PLANS,
    short.STUDY: "14ce215b6449f8a4a4f7380de635b1145fa999bc421974eefeb8289d7277f7c3",
}
ARMS = ("height", *pred.ARMS)
FIELDS = ("valid", "incidence", "oriented", "collapsed", "exact", "complete", "named")
INF = 10**6


def align(masks, fac, origin, needs, legal):
    terms = []
    for p, dist in needs.items():
        score = [
            float(w == origin[p]) if support.distances(w) == dist else -np.inf
            for w in masks[p]
        ]
        if max(score) == -np.inf:
            return None
        terms.append(((p,), np.asarray(score)))
    if legal:
        for axes, ids in fac.values():
            if axes[0] in needs:
                if not set(axes) <= needs.keys():
                    raise ValueError("Broken component")
                terms.append((axes, np.where(ids >= 0, 0.0, -np.inf)))
    best = pred.maximize({p: len(masks[p]) for p in needs}, terms)
    return best[1] if best else None


def witness(s, p, target, truth):
    masks, fac = pred.factors(s, p["picks"])
    src = {k[0]: v for k, v in support.catalog(p).items() if len(k) == 1}
    left = support.rings(support.labels(p), True)
    right = support.rings(support.annotated(target, truth=truth), True)
    if len(left) != len(right):
        raise ValueError("Not signed")
    pairs = {}
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            for _, needs in support.correspondences(a, b, target[0]):
                for legal in (False, True):
                    w = align(masks, fac, src, needs, legal)
                    if w is None:
                        break
                    edits = sum(masks[x][v] != src[x] for x, v in w.items())
                    k = (legal, i, j)
                    if k not in pairs or edits < pairs[k][0]:
                        pairs[k] = edits, w
    out = {}
    for legal, name in enumerate(("mask", "legal")):
        costs = np.full((len(left), len(right)), INF)
        for (mode, i, j), (d, _) in pairs.items():
            if mode == legal:
                costs[i, j] = d
        a, b = linear_sum_assignment(costs)
        if costs[a, b].max() == INF:
            continue
        choice = {}
        for i, j in zip(a, b, strict=True):
            choice.update(pairs[legal, i, j][1])
        m = {p: masks[p][v] for p, v in choice.items()}
        v = support.model.rebind(p, m)
        if contour_key(*support.named(v)) != contour_key(*target):
            raise ValueError("Incorrect witness")
        if legal:
            ids = pred.indices(s, fac, choice)
            actual = s.unpack(ids, np.zeros_like(s.ind), np.zeros_like(s.ind))
            if actual["actions"] != v["actions"]:
                raise ValueError("Unencodable witness")
        out[name] = {"edits": int(costs[a, b].sum()), "masks": m}
    return out


def grade(p, target, truth):
    z = base.grade(p, target, truth)
    return {**z, "collapsed": levels(support.named(p), target)["collapsed"]}


def ceiling(s, p, target, truth, z):
    w = witness(s, p, target, truth) if z["oriented"] else {}
    if not (z["exact"] <= int("legal" in w) <= int("mask" in w) <= z["oriented"]):
        raise ValueError("Inconsistent support")
    if int(w.get("legal", {}).get("edits") == 0) != z["exact"]:
        raise ValueError("Changed original")
    return {
        "witness": w,
        "trace": {
            **{k: z[k] for k in FIELDS},
            "mask": int("mask" in w),
            "legal": int("legal" in w),
            "one": int(w.get("legal", {}).get("edits") == 1),
        },
    }


def assess(s, items, sig, ref):
    p, h, a, q = items
    name = pred.prior.base.STUDY
    if p["input"][name] != sig[name] or q["input"][name] != sig[name]:
        raise ValueError("Changed inputs")
    target = base.old.structure(json.loads(ref["geometry_text"]))
    truth = base.expected(*base.reference(ref))
    original = h["plans"]["height"]
    old = support.model.ranked(support.named(original))
    outputs = {}
    for k, v in {"height": original, **p["plans"]}.items():
        if support.model.ranked(support.named(v)) != old:
            raise ValueError("Rank drift")
        z = grade(v, target, truth)
        if k == "height" and z != {**a["outputs"][k], "collapsed": z["collapsed"]}:
            raise ValueError("Source drift")
        outputs[k] = {
            "changed": int(v["actions"] != original["actions"]),
            "commands": int(v["operations"] != original["operations"]),
            **{m: z[m] for m in FIELDS},
        }
    row = {
        **{k: a[k] for k in ("unseen", "novel", "group")},
        "scores": outputs,
        **ceiling(s, original, target, truth, outputs["height"]),
    }
    if q.get("position", 0):
        v = q["plan"]
        z = grade(v, target, truth)
        if any(z[k] != x for k, x in q["scores"].items()):
            raise ValueError("Shortlist drift")
        row["short"] = ceiling(s, v, target, truth, z)
    return row


def gate(t):
    return int(
        t["all", "balanced"]["exact"] >= 5 + t["all", "height"]["exact"]
        and t["novel", "balanced"]["exact"] >= t["novel", "height"]["exact"]
        and t["all", "balanced"]["named"] >= t["all", "height"]["named"]
    )


def tables(rows):
    t = {}
    pairs = []
    limits = []
    delta = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42), ("short", 6)):
        sub = (
            [r["short"] for r in rows if "short" in r]
            if g == "short"
            else [r for r in rows if g == "all" or r[g]]
        )
        if len(sub) != n:
            raise ValueError("Cohort drift")
        limits.append(
            {
                "group": g,
                "n": n,
                **{k: sum(r["trace"][k] for r in sub) for k in sub[0]["trace"]},
            }
        )
        if g == "short":
            continue
        for k in ARMS:
            seq = [r["scores"][k] for r in sub]
            t[g, k] = {
                "group": g,
                "arm": k,
                "n": n,
                **{m: sum(x[m] for x in seq) for m in seq[0]},
            }
        for k, h in (
            ("balanced", "height"),
            ("mask", "height"),
            ("peak", "height"),
            ("peak", "balanced"),
            ("balanced", "mask"),
        ):
            for m in ("collapsed", "exact", "complete", "named"):
                d = [r["scores"][k][m] - r["scores"][h][m] for r in sub]
                pairs.append(
                    {
                        "group": g,
                        "arm": k,
                        "control": h,
                        "metric": m,
                        "gain": d.count(1),
                        "loss": d.count(-1),
                    }
                )
                if g == "all":
                    delta.append(d)
    ci = cluster([r["group"] for r in rows], np.column_stack(delta))
    intervals = [
        {**p, **{k: v[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")}}
        for p, v in zip([r for r in pairs if r["group"] == "all"], ci, strict=True)
    ]
    return {
        "rank_mask_scores.csv": list(t.values()),
        "rank_mask_pairs.csv": pairs,
        "rank_mask_limits.csv": limits,
        "rank_mask_intervals.csv": intervals,
        "rank_mask_gate.csv": [{"draw": gate(t)}],
    }


def run(root, paired, refs, full, published):
    bank = root / "regional_fit/all/done.json"
    cfg = read(root / pred.STUDY / "protocol.json")
    if not (
        digest(bank) == BANK
        and cfg["spec"] == digest(pred.SPEC)
        and cfg["code"] == digest(Path(pred.__file__))
        and cfg["paired"] == digest(paired / "paired.json")
        and read(root / short.STUDY / "protocol.json")["refs"] == digest(refs)
    ):
        raise ValueError("Changed sources")
    s = pred.decoder(read(bank))
    cohort = base.old.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": SOURCES,
        "paired": cfg["paired"],
        "refs": digest(refs),
        "bank": BANK,
        "modules": [
            digest(Path(m.__file__))
            for m in (base, pred, store, support, support.model, short)
        ],
        "helpers": signature(
            (
                "cluster_plan_rules",
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "audit_sewn_order",
                "grade_typed_links",
                "grade_conditional_links",
                "stitch_topology",
                "score_coupled_images",
                "header_coverage",
            )
        ),
    }

    def process(i, items, sig):
        return assess(s, items, sig, cohort[i - 1])

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
