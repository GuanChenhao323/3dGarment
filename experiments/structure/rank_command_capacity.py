"""Reference-only capacity under a single exact contour and bundle correspondence."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_bundles import levels, options_for, rooted
from audit_ordered_instructions import annotated, bottleneck, match, quality, rings
from predict_stitch_program import digest, read
from scipy.optimize import linear_sum_assignment
from score_anonymous_beam import shape
from seam_fragments import signature
from typed_capacity import catalog

from experiments.structure import grade_rank_mask_energy as prior

pred = prior.pred
base = prior.base
store = prior.store
support = prior.support
STUDY = "rank_command_capacity"
SPEC = Path("docs/rank-command-capacity.md")
SOURCES = {
    **prior.SOURCES,
    prior.STUDY: "00d39f80d1c2cd3e92ed6349622351e68c73c95769bfe25b8b860c243a6d6138",
}
ARMS = ("signed", "signed_menu", "exact", "exact_menu", "legal_menu")
METRICS = ("structure", "kind", "donor", "full")


def vector_score(bundle, labels, required):
    best = (0, -1)
    for t, vec in enumerate(labels):
        level = 4
        for (_, _, f), op, target in zip(bundle, vec, required, strict=True):
            mark = (
                (op[0], op[1] == (f // 2), op[2], None)
                if op
                else ("seam_equal", False, None, None)
            )
            level = min(level, quality(mark, target))
        if level > best[0]:
            best = level, t
    return best


def solve_component(cat, p, masks, fac, needs, dest):
    domain = {
        x: [j for j, m in enumerate(masks[x]) if support.distances(m) == d]
        for x, d in needs.items()
    }
    sizes = {x: len(v) for x, v in domain.items()}
    if not all(sizes.values()):
        return None
    tables = []
    for g, (axes, ids) in fac.items():
        key, opts = cat[g]
        if len(key) == 1 or key[0] not in needs:
            continue
        bundle = opts[p["picks"][g]][0]
        wanted = [dest[(key[0], i)] for i, _, _ in bundle]
        vals = np.zeros(tuple(sizes[x] for x in axes), dtype=int)
        picks = np.full(vals.shape, -1)
        valid = ids[ids >= 0]
        # Use the option's global id, which indexes the flattened training vocabulary.
        if not valid.size:
            raise ValueError("No source option")
        for t in np.ndindex(vals.shape):
            state = tuple(domain[x][u] for x, u in zip(axes, t, strict=True))
            idx = ids[state]
            if idx < 0:
                continue
            links, labels, _ = opts[idx - p["offsets"][g]]
            if [e[2] for e in links] != [e[2] for e in bundle]:
                raise ValueError("Changed signs")
            vals[t], picks[t] = vector_score(links, labels, wanted)
        tables.append((g, axes, vals, picks))
    for level in (4, 3, 2, 1):
        terms = [(axes, np.where(v >= level, 0.0, -np.inf)) for _, axes, v, _ in tables]
        best = pred.maximize(sizes, terms)
        if best:
            c = best[1]
            slots = {x: domain[x][j] for x, j in c.items()}
            vectors = {g: int(t[tuple(c[x] for x in axes)]) for g, axes, _, t in tables}
            return level, slots, vectors
    return None


def flexible(s, bank, cat, p, tgt):
    masks, fac = pred.factors(s, p["picks"])
    left = rings(support.labels(p), True)
    right = rings(tgt, True)
    first = {**p, "offsets": s.offsets}
    scores = np.zeros((len(left), len(right)), dtype=int)
    winners = {}
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            if len(a) != len(b):
                continue
            for root in b:
                mapping = rooted(a, b, min(a), root)
                if mapping is None:
                    continue
                needs = {}
                for (x, r), v in sorted(mapping.items()):
                    n = tgt[0][v[0]]
                    gap = n if r < 0 else (b[v][0][1] - v[1] - 1) % n
                    needs.setdefault(x, []).append(gap)
                out = solve_component(
                    cat,
                    first,
                    masks,
                    fac,
                    {x: tuple(v) for x, v in needs.items()},
                    {x: b[y][3] for x, y in mapping.items()},
                )
                if out and out[0] > scores[i, j]:
                    scores[i, j] = out[0]
                    winners[i, j] = out[1:]
                    if out[0] == 4:
                        break
    level = bottleneck(scores)
    if not level:
        return 0, None
    slots = {}
    vectors = {}
    for ij in zip(*linear_sum_assignment((scores < level).astype(int)), strict=True):
        a, b = winners[ij]
        slots.update(a)
        vectors.update(b)
    ids = pred.indices(s, fac, slots)
    zeros = np.zeros_like(s.ind)
    v = s.unpack(ids, zeros, zeros)
    starts = np.cumsum([0] + [max(1, len(x)) for x in bank])
    raw = np.zeros(starts[-1])
    for g, t in vectors.items():
        if not 0 <= t < len(bank[ids[g]]):
            raise ValueError("Vector outside menu")
        raw[starts[ids[g]] + t] = 1.0
    v = pred.dec.attach(s, v, bank, raw)
    if match(rings(support.labels(v), False), rings(tgt, False)) != level:
        raise ValueError("Witness level drift")
    return level, {
        "picks": v["picks"],
        "vectors": sorted([int(g), t] for g, t in vectors.items()),
    }


def analyze(s, bank, cat, p, tgt, trace):
    if not trace["oriented"]:
        return {"values": dict.fromkeys(ARMS, 0)}
    orig = annotated(shape(p["actions"]), ops=p["operations"])
    options = options_for(p, cat)
    signed = levels(rings(orig, True), rings(tgt, True), options)
    exact = levels(rings(orig, False), rings(tgt, False), options)
    value, w = flexible(s, bank, cat, p, tgt)
    if not (
        signed[0]
        and bool(exact[0]) == trace["exact"]
        and bool(value) == trace["legal"]
        and exact[0] <= signed[0]
        and exact[1] <= min(value, signed[1])
    ):
        raise ValueError("Non-nested results")
    return {
        "values": dict(zip(ARMS, (*signed[:2], *exact[:2], value), strict=True)),
        "witness": w,
    }


def tables(rows):
    results = []
    changes = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42), ("short", 6)):
        sub = (
            [r["short"] for r in rows if "short" in r]
            if g == "short"
            else [r for r in rows if g == "all" or r[g]]
        )
        if len(sub) != n:
            raise ValueError("Group size")
        for k in ARMS:
            results.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    **{
                        m: sum(r["values"][k] >= j for r in sub)
                        for j, m in enumerate(METRICS, 1)
                    },
                }
            )
        for k in ("signed_menu", "exact_menu"):
            for j, m in enumerate(METRICS, 1):
                d = [
                    int(r["values"]["legal_menu"] >= j) - int(r["values"][k] >= j)
                    for r in sub
                ]
                changes.append(
                    {
                        "group": g,
                        "control": k,
                        "metric": m,
                        "gain": d.count(1),
                        "loss": d.count(-1),
                    }
                )
    new = [
        r["values"]["legal_menu"]
        for r in rows
        if r["values"]["legal_menu"] and not r["values"]["exact_menu"]
    ]
    return {
        "rank_command_scores.csv": results,
        "rank_command_changes.csv": changes,
        "rank_command_decision.csv": [
            {
                "new": len(new),
                "kind": sum(x >= 2 for x in new),
                "donor": sum(x >= 3 for x in new),
                "full": new.count(4),
                "numerical": int(2 * new.count(4) < len(new)),
            }
        ],
    }


def run(root, paired, refs, full, published):
    model = root / "regional_fit/all/done.json"
    cfg = read(root / prior.STUDY / "protocol.json")
    if not (
        digest(model) == prior.BANK
        and cfg["paired"] == digest(paired / "paired.json")
        and cfg["refs"] == digest(refs)
        and cfg["code"] == digest(Path(prior.__file__))
    ):
        raise ValueError("Source drift")
    m = read(model)
    cat = catalog(m)
    s = pred.decoder(m)
    cohort = base.old.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": SOURCES,
        "paired": cfg["paired"],
        "refs": digest(refs),
        "bank": prior.BANK,
        "modules": [
            digest(Path(mod.__file__)) for mod in (prior, base, pred, store, support)
        ],
        "helpers": signature(
            (
                "audit_ordered_bundles",
                "audit_ordered_instructions",
                "typed_capacity",
                "score_coupled_images",
                "plan_typed_links",
                "score_rule_recovery",
            )
        ),
    }

    def process(i, items, sig):
        _, h, _, q, b = items
        if b["input"] != {k: sig[k] for k in prior.SOURCES}:
            raise ValueError("Mismatched case")
        ref = cohort[i - 1]
        tgt = annotated(
            base.old.structure(json.loads(ref["geometry_text"])),
            truth=base.expected(*base.reference(ref)),
        )
        result = analyze(s, m["bank"], cat, h["plans"]["height"], tgt, b["trace"])
        if "short" in b:
            result["short"] = analyze(
                s, m["bank"], cat, q["plan"], tgt, b["short"]["trace"]
            )
        return {**result, "novel": b["novel"], "unseen": b["unseen"]}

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
