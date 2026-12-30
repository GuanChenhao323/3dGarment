"""Replay changed assignments on immutable drawings with alternate panel samples."""

import argparse
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from free_boundary_lengths import restore
from predict_stitch_program import digest, read
from rematch_coupled_images import changes
from score_stitch_program import checked, matched_ops

from experiments.structure import panel_distance_audit as prev
from sewable.eval import metrics
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import expand

STUDY = "panel_phase_check"
SPEC = Path("docs/panel-phase-check.md")
store = prev.store
audit = prev.screen.audit
project = prev.grade.project
ARCHIVES = {
    prev.grade.STUDY: prev.ARCHIVES[prev.grade.STUDY],
    project.STUDY: "093e2f1822ebc28f131bb52e0a25e8b82566454d1515227465fcbfec660a00ec",
}
VARIANTS = {
    "official": (2.0, False),
    "half_phase": (2.0, True),
    "one_mm": (1.0, False),
    "half_mm": (0.5, False),
}
ARMS = ("swap", "point")
FIELDS = (
    "complete",
    "matched",
    "full_rule",
    "post_complete",
    "lost",
    "reassigned",
    "over",
    "self_pass",
    "t1_fail",
    "t2",
    "verified",
    "joint",
)


def shifted(poly, n):
    points = np.vstack((poly, poly[:1]))
    s = np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    if s[-1] < 1e-9:
        return poly[:1].copy()
    t = (np.arange(n) + 0.5) * s[-1] / n
    return np.column_stack([np.interp(t, s, x) for x in points.T])


def panels(p, key):
    step, shift = VARIANTS[key]
    g = metrics._geoms(p, step, "centroid")
    if shift:
        for x in g:
            x.samples = shifted(x.poly, len(x.samples))
    return g


def match(p, gt, truth, target, key):
    mapping = metrics._match_geoms(panels(p, key), target, None)
    g, z = intent_transfer(p, gt, truth, matching=mapping)
    ops = matched_ops(g)
    if z["n_declared"] or len(ops) != z["n_gt_match"]:
        raise ValueError("Assignment drift")
    return (
        g,
        ops,
        z["per_stitch"],
        int(len(ops) == len(gt.stitches) == len(p.stitches) > 0),
    )


def replay(d, ref, targets):
    obj = d["drawing"]["geometry"]
    p = prev.trace.parsed(obj)
    sol = d["solutions"]["image"]
    if sol["status"] != "ok":
        raise ValueError("Expected successful projection")
    q = restore(p, **sol["step"])
    ops = expand(obj, d["rules"]["image"])
    gt, truth = ref
    expected = audit.expected(*ref)
    result = {}
    for key, target in targets.items():
        g, before, links, ok = match(p, gt, truth, target, key)
        _, after, updated, post = match(q, gt, truth, target, key)
        transition = changes(links, updated)
        report, _, seen = checked(q, g)
        cut = int(report["summary"]["T1"]["status"] == "fail")
        t2 = int(
            bool(before)
            and seen == {pair(s.a, s.b) for s in q.stitches}
            and t2_from_report(report)
        )
        over = len(audit.compare(q, before))
        verified = int(
            t2
            and ok
            and not over
            and not cut
            and post
            and not audit.compare(q, after)
            and transition["same_match"] == len(before)
        )
        z = {
            "valid": 1,
            "verified": verified,
            "complete": ok,
            "matched": len(before),
            "post_complete": post,
            "lost": transition["lost"],
            "reassigned": transition["reassigned"],
            "t2": t2,
            "t1_fail": cut,
            "over": over,
        }
        scores = audit.program(
            q, z, ops, expected, obj["stitches"], {"correspondence": links}, 0
        )
        result[key] = {k: scores[k] for k in FIELDS}
    return result


def evaluate(items, sig, ref):
    hist, projected = items
    if hist["input"][project.STUDY] != sig[project.STUDY] or not hist["selected"]:
        raise ValueError("Unmatched projection")
    base = hist["scores"]
    if base["point"]["raw"]["complete"] == base["swap"]["raw"]["complete"]:
        return {"selected": 0}
    pair_ref = audit.reference(ref)
    target = {key: panels(pair_ref[0], key) for key in VARIANTS}
    scores = {a: replay(projected["entries"][a], pair_ref, target) for a in ARMS}
    for a in ARMS:
        for k in FIELDS:
            if scores[a]["official"][k] != base[a]["final"][k]:
                raise ValueError("Official drift " + a + " " + k)
    return {"selected": 1, "results": scores}


def tables(rows):
    seq = [r["results"] for r in rows if r["selected"]]
    if len(rows) != 500 or len(seq) != 8:
        raise ValueError("Wrong conditional cohort")
    result = []
    for metric in ("complete", "full_rule", "verified", "joint"):

        def delta(r, key, m=metric):
            return r["swap"][key][m] - r["point"][key][m]

        for key in VARIANTS:
            result.append(
                {
                    "metric": metric,
                    "sampling": key,
                    "n": len(seq),
                    **{a: sum(r[a][key][metric] for r in seq) for a in ARMS},
                    "gain": sum(delta(r, key) == 1 for r in seq),
                    "loss": sum(delta(r, key) == -1 for r in seq),
                    "kept_gain": sum(
                        delta(r, key) == delta(r, "official") == 1 for r in seq
                    ),
                    "kept_loss": sum(
                        delta(r, key) == delta(r, "official") == -1 for r in seq
                    ),
                    "all_gain": sum(
                        all(delta(r, k) == 1 for k in VARIANTS) for r in seq
                    ),
                    "all_loss": sum(
                        all(delta(r, k) == -1 for k in VARIANTS) for r in seq
                    ),
                }
            )
    return {"panel_phase_check.csv": result}


def run(root, paired, refs, full, published):
    cfg = read(root / prev.grade.STUDY / "protocol.json")
    if cfg["paired"] != digest(paired / "paired.json") or cfg["refs"] != digest(refs):
        raise ValueError("Input drift")
    tag = {
        "archives": ARCHIVES,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "modules": [digest(Path(m.__file__)) for m in (prev, metrics, audit, store)],
    }
    pop = store.old.cohort(paired, refs)
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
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
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
