"""Reopen fully pinned panels and keep every accepted continuous correction."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import arc_cut as solver
from experiments.structure import grade_continuous_cut as prior
from sewable.gen.stitch_program import expand

SPEC = Path("docs/arc-cut.md")
STUDY = "arc_cut"
ARCHIVES = {
    prior.STUDY: "ca7f64c7615eb6d864fd8746e7cc777684f22b6249a1e7eb1f51fe8610f9e9b1",
    **prior.ARCHIVES,
}
audit = prior.audit
MODES = ("rigid", "flexible")


def restore(q, old):
    result = q.copy()
    for k, r in old["moves"]["sewn"].items():
        target = result.panels[k]
        target.vertices[:] = r["vertices"]
        target.sync_edges()
        for e, controls in zip(target.edges, r["controls"], strict=True):
            if len(e.pts) != len(controls) + 2:
                raise ValueError("Missing control")
            for i, v in enumerate(controls, 1):
                e.pts[i] = np.asarray(v)
        if solver.old.cut.flags(target):
            raise ValueError("Lost previous success")
    return result


def repair(q, raw, old):
    start = restore(q, old)
    issues = {t[0] for t in audit.failures(start)}
    locked = {k for k, s in old["search"].items() if s["fixed"] == "locked"}
    if (
        not locked <= issues
        or issues != set(old["search"]) - old["moves"]["sewn"].keys()
    ):
        raise ValueError("Wrong flow")
    sewn = {tuple(v) for s in q.stitches for v in (s.a, s.b)}
    drafts = {m: start.copy() for m in MODES}
    moves = {m: {} for m in MODES}
    log = {}
    for k in sorted(locked):
        p = start.panels[k]
        keep = {j for j in range(p.n_edges()) if (k, j) in sewn}
        log[k] = {}
        y = None
        for m, d in drafts.items():
            if y is not None:
                log[k][m] = ["retained"]
            else:
                y, log[k][m] = solver.repair(raw.panels[k], p, keep, m == "flexible")
            if y is None:
                continue
            d.panels[k] = y
            delta = np.abs(solver.angles(y) - solver.angles(p))
            drift = [
                abs(e.length() - f.length())
                for e, f in zip(p.edges, y.edges, strict=True)
            ]
            moves[m][k] = {
                "vertices": y.vertices.tolist(),
                "u": solver.angles(y).tolist(),
                "sweep": float(2 * delta.max()),
                "cost": solver.certificate(raw.panels[k], y),
                "protected": max((drift[j] for j in keep), default=0.0),
                "other": [v for j, v in enumerate(drift) if j not in keep],
            }
    for m, d in drafts.items():
        if {t[0] for t in audit.failures(d)} != issues - set(moves[m]):
            raise ValueError("Panel status drift")
    return drafts, log, moves, int(bool(issues) and issues <= locked), start


def arm(record, key, old, ref, exact):
    d = record["drawing"]
    obj = d["geometry"]
    raw = prior.prior.parsed(obj)
    q = prior.prior.restore(raw, **record["solutions"][key]["step"])
    drafts, log, moves, only, start = repair(q, raw, old)
    orig = old["scores"]["baseline"]
    previous = old["scores"]["sewn"]
    scores = {"baseline": orig, "sewn": previous}
    proof = {}
    if log:
        gt = audit.reference(ref)
        base, tr, p = audit.initial(d, *gt, None)
        trace = audit.as_trace(tr)
        ctx = audit.mapping_of(p, ref, trace)
        args = (
            p,
            ctx,
            trace,
            q,
            orig,
            base,
            exact,
            expand(obj, record["rules"][key]),
            audit.expected(*gt),
            obj,
        )
        s, _ = prior.score_variant(start, *args)
        if any(s[k] != previous[k] for k in s):
            raise ValueError("S282 replay")
    for m, y in drafts.items():
        if not moves[m]:
            scores[m] = previous
        else:
            scores[m], proof[m] = prior.score_variant(y, *args)
    return {
        "scores": scores,
        "proof": proof,
        "moves": moves,
        "search": log,
        "only": only,
    }


def evaluate(items, sig, ref, i):
    prev, novel, draw, hist = items
    if (
        prev["input"] != {k: sig[k] for k in prior.ARCHIVES}
        or prev["novel"] != hist["novel"]
    ):
        raise ValueError("Mismatch")
    if not hist["novel"] and i > 8:
        return {"novel": 0}
    a = prior.prior.check.entry(draw, "coupled_image")
    b = prior.prior.check.entry(novel["generated"], "coupled_declared")
    return {
        "novel": int(hist["novel"]),
        "autonomous": arm(a, "image", prev["autonomous"], ref, hist["exact"]),
        "supplied": arm(b, "declared", prev["supplied"], ref, 1),
    }


def summary(seq, a):
    results = []
    pairs = []
    status = []
    for m in ("baseline", "sewn", *MODES):
        group = [r["scores"][m] for r in seq]
        v = [z for r in seq for z in r["moves"].get(m, {}).values()]
        results.append(
            {
                "arm": a,
                "method": m,
                "n": len(seq),
                "panels": len(v),
                "peak_um": max(t["peak_um"] for t in group),
                "arc_um": round(1000 * max((t["cost"] for t in v), default=0)),
                "sweep_mrad": round(1000 * max((t["sweep"] for t in v), default=0)),
                "sewn_nm": round(1e6 * max((t["protected"] for t in v), default=0)),
                "free_um": round(1000 * sum(sum(t["other"]) for t in v)),
                **{k: sum(t[k] for t in group) for k in prior.previous.METRICS},
            }
        )
        if m not in MODES:
            continue
        failures = [rec[m][-1] for r in seq for rec in r["search"].values()]
        status.append(
            {
                "arm": a,
                "method": m,
                "locked": len(failures),
                "affected": sum(bool(r["search"]) for r in seq),
                "only": sum(r["only"] for r in seq),
                **{
                    k: failures.count(k)
                    for k in (
                        "whole",
                        "quarter",
                        "retained",
                        "optimizer",
                        "no_guard",
                        "length",
                        "motion",
                        "sweep",
                        "cut",
                        "degenerate",
                    )
                },
            }
        )
        for b in (
            ("baseline", "sewn") if m == "rigid" else ("baseline", "sewn", "rigid")
        ):
            for k in prior.previous.PAIRED:
                diff = [r["scores"][m][k] - r["scores"][b][k] for r in seq]
                pairs.append(
                    {
                        "arm": a,
                        "method": m,
                        "control": b,
                        "metric": k,
                        "higher": diff.count(1),
                        "lower": diff.count(-1),
                        "same": diff.count(0),
                    }
                )
    return results, pairs, status


def tables(rows):
    seq = [r for r in rows if r["novel"]]
    if len(rows) != 500 or len(seq) != 42:
        raise ValueError("Wrong support")
    outputs = {
        "arc_cut_scores.csv": [],
        "arc_cut_pairs.csv": [],
        "arc_cut_search.csv": [],
    }
    for a in prior.ARMS:
        for out, extra in zip(
            outputs.values(), summary([r[a] for r in seq], a), strict=True
        ):
            out.extend(extra)
    return outputs


def run(root, paired, refs, full, published):
    cfg = read(root / prior.src.STUDY / "protocol.json")
    if cfg["refs"] != digest(refs) or cfg["paired"] != digest(paired / "paired.json"):
        raise ValueError("Source drift")
    tag = {
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "modules": [
            digest(Path(m.__file__)) for m in (prior, solver, prior.previous, audit)
        ],
        "helpers": signature(
            (
                "free_boundary_lengths",
                "guard_cut_geometry",
                "run_free_boundary",
                "score_stitch_vertex",
            )
        ),
    }
    store = prior.src.store
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], i),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)

    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
