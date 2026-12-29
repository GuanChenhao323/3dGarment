"""Compare nested sets of protected lengths with unchanged independent grading."""

import argparse
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import continuous_cut as solver
from experiments.structure import grade_reflection as previous
from sewable.gen.stitch_program import expand

src = previous.src
prior = previous.prior
audit = src.audit
STUDY = "continuous_cut"
SPEC = Path("docs/continuous-cut.md")
ARCHIVES = previous.ARCHIVES
ARMS = previous.ARMS
MODES = ("baseline", "fixed", "sewn")
score_variant = previous.score_variant


def select(raw, q):
    names = sorted({k[0] for k in audit.failures(q)})
    sewn = {tuple(addr) for seam in q.stitches for addr in (seam.a, seam.b)}
    drafts = {m: q.copy() for m in MODES[1:]}
    choices = {m: {} for m in drafts}
    records = {}
    for k in names:
        p = q.panels[k]
        full = set(range(p.n_edges()))
        needed = {i for i in full if (k, i) in sewn}
        info = records[k] = {}
        candidate = None
        for m, y in drafts.items():
            if candidate is not None:
                info[m] = "retained"
            elif m == "sewn" and full == needed:
                info[m] = "identical"
            else:
                candidate, info[m] = solver.repair(
                    raw.panels[k], p, full if m == "fixed" else needed
                )
            if candidate is None:
                continue
            delta = [
                abs(e.length() - f.length())
                for e, f in zip(p.edges, candidate.edges, strict=True)
            ]
            motion = solver.cut.hull(raw.panels[k], candidate)
            drift = max((delta[i] for i in needed), default=0.0)
            if motion > 10 + 1e-6 or drift > 1e-6:
                raise ValueError("Budget drift")
            y.panels[k] = candidate
            free = [delta[i] for i in sorted(full - needed)]
            choices[m][k] = {
                "hull": motion,
                "drift": drift,
                "free": free,
                "vertices": candidate.vertices.tolist(),
                "controls": [
                    [v.tolist() for v in e.pts[1:-1]] for e in candidate.edges
                ],
            }
    for m, y in drafts.items():
        if {k[0] for k in audit.failures(y)} != set(names) - set(choices[m]):
            raise ValueError("Different accepted cut")
    return drafts, records, choices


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


def summarise(seq, arm):
    out = []
    pairs = []
    stages = []
    for m in MODES:
        zs = [r["scores"][m] for r in seq]
        changed = [r["moves"].get(m, {}) for r in seq]
        panels = [v for obj in changed for v in obj.values()]
        free = [x for z in panels for x in z["free"]]
        out.append(
            {
                "arm": arm,
                "method": m,
                "n": len(seq),
                "changed": sum(bool(x) for x in changed),
                "panels": len(panels),
                "peak_um": max(z["peak_um"] for z in zs),
                "hull_um": round(1000 * max((z["hull"] for z in panels), default=0)),
                "sewn_nm": round(1e6 * max((z["drift"] for z in panels), default=0)),
                "free_changed": sum(x > 1e-6 for x in free),
                "free_max_um": round(1000 * max(free, default=0)),
                "free_sum_um": round(1000 * sum(free)),
                **{k: sum(z[k] for z in zs) for k in previous.METRICS},
            }
        )
        if m == "baseline":
            continue
        counts = Counter(info[m] for r in seq for info in r["search"].values())
        for reason, n in sorted(counts.items()):
            stages.append({"arm": arm, "method": m, "status": reason, "n": n})
    for m, b in (("fixed", "baseline"), ("sewn", "baseline"), ("sewn", "fixed")):
        for k in previous.PAIRED:
            diff = [r["scores"][m][k] - r["scores"][b][k] for r in seq]
            pairs.append(
                {
                    "arm": arm,
                    "method": m,
                    "control": b,
                    "metric": k,
                    "higher": diff.count(1),
                    "lower": diff.count(-1),
                    "same": diff.count(0),
                }
            )
    return out, pairs, stages


def tables(rows):
    seq = [r for r in rows if r["novel"]]
    if len(seq) != 42 or len(rows) != 500:
        raise ValueError("Wrong cohort")
    tables = {
        "continuous_cut_scores.csv": [],
        "continuous_cut_changes.csv": [],
        "continuous_cut_search.csv": [],
    }
    for arm in ARMS:
        for out, extra in zip(
            tables.values(), summarise([r[arm] for r in seq], arm), strict=True
        ):
            out.extend(extra)
    return tables


def run(root, paired, refs, full, published):
    cfg = read(root / src.STUDY / "protocol.json")
    if cfg["refs"] != digest(refs) or cfg["paired"] != digest(paired / "paired.json"):
        raise ValueError("Source drift")
    tag = {
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "modules": [
            digest(Path(m.__file__))
            for m in (src, prior, previous, solver, solver.cut, audit)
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
