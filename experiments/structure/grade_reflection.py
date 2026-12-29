"""Test length-preserving cut changes after the frozen Coupled solver."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import cut_reflection as move
from experiments.structure import feedback_trace as prior
from sewable.gen.stitch_program import expand

src = prior.src
audit = src.audit
STUDY = "cut_reflection"
SPEC = Path("docs/cut-reflection.md")
ARCHIVES = {
    src.STUDY: prior.ARCHIVES[src.STUDY],
    src.draw.STUDY: prior.ARCHIVES[src.draw.STUDY],
    **src.ARCHIVES,
}
ARMS = ("autonomous", "supplied")
MODES = ("baseline", "single", "chain")
METRICS = (
    "complete",
    "matched",
    "t1_fail",
    "t2",
    "strict",
    "verified",
    "full_rule",
    "joint",
    "self_pass",
    "post_complete",
    "lost",
    "reassigned",
    "over",
    "fixed",
    "harmed",
    "iou_ppm",
    "f1_ppm",
    "cd_um",
)
PAIRED = ("t1_fail", "t2", "verified", "joint", "post_complete")


def select(raw, q):
    names = sorted({k[0] for k in audit.failures(q)})
    records = {k: move.search(raw.panels[k], q.panels[k]) for k in names}
    drafts = {}
    choices = {}
    for m in MODES[1:]:
        y = q.copy()
        chosen = {}
        for k, v in records.items():
            r = move.choose(q.panels[k], v, m == "single")
            if r is not None:
                y.panels[k], chosen[k] = r
                if move.hull(raw.panels[k], y.panels[k]) > 10 + 1e-6:
                    raise ValueError("Control hull budget exceeded")
        if {k[0] for k in audit.failures(y)} != set(names) - set(chosen):
            raise ValueError("Wrong residual panels")
        if audit.displacement(raw, y) > 10.00001:
            raise ValueError("Vertex budget")
        for k, z in q.panels.items():
            if any(
                abs(e.length() - f.length()) > 1e-6
                for e, f in zip(z.edges, y.panels[k].edges, strict=True)
            ):
                raise ValueError("Length drift")
        drafts[m] = y
        choices[m] = chosen
    return drafts, records, choices


def score_variant(y, raw, ctx, trace, solved, orig, base, exact, ops, truth, obj):
    z = {k: orig[k] for k in (*audit.FIELDS, "peak_um")}
    if set(audit.compare(y, trace["oracle"])) != set(
        audit.compare(solved, trace["oracle"])
    ):
        raise ValueError("Changed directed failures")
    fail = int(bool(audit.failures(y)))
    z.update(
        t1_fail=fail,
        cut_directed=z["directed"] * (1 - fail),
        peak_um=round(1000 * audit.displacement(raw, y)),
    )
    post, detail = audit.grade(y, ctx, trace, z)
    z.update(post, exact_verified=post["verified"] * exact)
    audit.check(z, base, exact)
    s = audit.program(y, z, ops, truth, obj["stitches"], trace, exact)
    if s["self_bad"] != orig["self_bad"] or src.bad(y, ops) != src.bad(solved, ops):
        raise ValueError("Changed commands")
    return s, detail


def evaluate_arm(record, key, orig, ref, exact):
    d = record["drawing"]
    obj = d["geometry"]
    op = expand(obj, record["rules"][key])
    raw = prior.parsed(obj)
    q = prior.restore(raw, **record["solutions"][key]["step"])
    if not orig["valid"] or int(bool(audit.failures(q))) != orig["t1_fail"]:
        raise ValueError("Original cut mismatch")
    drafts, records, choices = select(raw, q)
    grades = {"baseline": orig}
    proofs = {}
    if any(choices.values()):
        gt = audit.reference(ref)
        base, tr, p = audit.initial(d, *gt, None)
        trace = audit.as_trace(tr)
        ctx = audit.mapping_of(p, ref, trace)
        truth = audit.expected(*gt)
        original, _ = score_variant(
            q, p, ctx, trace, q, orig, base, exact, op, truth, obj
        )
        if any(orig[k] != v for k, v in original.items()):
            raise ValueError("Different independent baseline")
    for m, y in drafts.items():
        if not choices[m]:
            grades[m] = orig
        else:
            grades[m], proofs[m] = score_variant(
                y, p, ctx, trace, q, orig, base, exact, op, truth, obj
            )
    return {"scores": grades, "moves": choices, "search": records, "proof": proofs}


def evaluate(items, sig, ref, i):
    novel, draw, hist = items
    if (
        hist["input"][src.draw.STUDY] != sig[src.draw.STUDY]
        or novel["input"][src.grade.STUDY] != sig[src.grade.STUDY]
        or novel["novel"] != hist["novel"]
    ):
        raise ValueError("Unpaired records")
    if not hist["novel"] and i > 8:
        return {"novel": 0}
    a = prior.check.entry(draw, "coupled_image")
    b = prior.check.entry(novel["generated"], "coupled_declared")
    return {
        "novel": int(hist["novel"]),
        "autonomous": evaluate_arm(
            a, "image", hist["scores"]["coupled_image"]["final"], ref, hist["exact"]
        ),
        "supplied": evaluate_arm(
            b, "declared", novel["scores"]["coupled_declared"]["final"], ref, 1
        ),
    }


def tables(rows):
    seq = [r for r in rows if r["novel"]]
    if len(seq) != 42 or len(rows) != 500:
        raise ValueError("Wrong scope")
    results = []
    search = []
    changes = []
    for a in ARMS:
        sub = [r[a] for r in seq]
        failed = [r for r in sub if r["search"]]
        panels = [z for r in sub for z in r["search"].values()]
        stats = {"arm": a, "n": len(seq), "failed": len(failed), "panels": len(panels)}
        for k in (
            "nontrivial",
            "inside",
            "valid",
            "in_budget",
            "possible",
            "bounded",
            "single",
        ):
            stats[k] = sum(p[k] for p in panels)
        for k in ("possible", "bounded", "single"):
            stats[k + "_designs"] = sum(
                all(z[k] for z in r["search"].values()) for r in failed
            )
        search.append(stats)
        for m in MODES:
            group = [r["scores"][m] for r in sub]
            moves = [v for r in sub for v in r["moves"].get(m, {}).values()]
            results.append(
                {
                    "arm": a,
                    "method": m,
                    "n": len(seq),
                    "changed": sum(bool(r["moves"].get(m)) for r in sub),
                    "panels": len(moves),
                    "internal": sum(v[1] > 1 for v in moves),
                    "peak_um": max(z["peak_um"] for z in group),
                    "hull_um": round(1000 * max((v[3] for v in moves), default=0)),
                    **{k: sum(z[k] for z in group) for k in METRICS},
                }
            )
        for m, b in (
            ("single", "baseline"),
            ("chain", "baseline"),
            ("chain", "single"),
        ):
            for k in PAIRED:
                diff = [r["scores"][m][k] - r["scores"][b][k] for r in sub]
                changes.append(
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
    return {
        "reflection_scores.csv": results,
        "reflection_search.csv": search,
        "reflection_changes.csv": changes,
    }


def run(root, paired, refs, full, published):
    cfg = read(root / src.STUDY / "protocol.json")
    if cfg["refs"] != digest(refs) or cfg["paired"] != digest(paired / "paired.json"):
        raise ValueError("Source drift")
    tag = {
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "modules": [digest(Path(m.__file__)) for m in (src, prior, move, audit)],
        "helpers": signature(
            (
                "free_boundary_lengths",
                "guard_cut_geometry",
                "run_free_boundary",
                "score_stitch_vertex",
            )
        ),
    }
    store = src.store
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
