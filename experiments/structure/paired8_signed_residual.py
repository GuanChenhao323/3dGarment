"""Exact component matching on archived pairs, with immutable projected lengths."""

import argparse
from pathlib import Path

import numpy as np
from audit_ordered_bundles import rooted
from audit_ordered_instructions import bottleneck, quality, rings
from predict_stitch_program import digest, read
from score_rule_recovery import expected, pair
from seam_fragments import signature

from experiments.structure import paired8_direction as directed
from experiments.structure import paired8_exclusive as prev
from sewable.check.seamline import seam_line_residual

store = prev.store
base = directed.base
STUDY = "paired8_signed_residual"
SPEC = Path("docs/paired8-signed-residual.md")
ARCHIVES = {
    **prev.ARCHIVES,
    prev.STUDY: "a16773d80d79f3ca6d9e14fc0f4afc31e7ed6a5a3361fcafa031100afd0a69b1",
}
POLICIES = (prev.G, prev.P, prev.M, "geometry_equal", "program_equal")
TESTS = (
    "signed",
    "panels",
    "edges",
    "residual",
    "commands",
    "together",
    "panel_residual",
    "panel_together",
)


def components(pattern, labels):
    panels, _, mate = directed.geom.system(pattern)
    sizes = {p: max(1, len(a)) for p, a in panels.items()}
    idx = {u: (p, i) for p, edges in panels.items() for i, u in enumerate(edges)}
    marks = {}
    for u, (v, f) in mate.items():
        kind, donor, value, length = labels[pair(u, v)]
        if donor not in (u, v):
            raise ValueError("Unknown donor")
        marks[idx[u]] = (idx[v], f, (kind, donor == u, value, length))
    return rings((sizes, marks), True), idx


def agreement(a, b, mapping, lengths, panels, edges):
    fixed = all(panels.get(u[0]) == v[0] for u, v in mapping.items())
    exact = fixed and all(
        edges.get(u) == v for u, v in mapping.items() if a[u][1] is not None
    )
    shape = rule = True
    for u, v in mapping.items():
        mate = a[u][1]
        if mate is None or u > mate:
            continue
        target = b[v][3]
        kind, donor, value, _ = target
        rule = rule and quality(a[u][3], target) == 4
        first, second = (u, mate) if donor else (mate, u)
        shape = (
            shape
            and seam_line_residual(kind, lengths[first], lengths[second], value) <= 3
        )
    return np.array(
        [
            True,
            fixed,
            exact,
            shape,
            rule,
            shape and rule,
            fixed and shape,
            fixed and shape and rule,
        ],
        dtype=np.int8,
    )


def possible(parts, targets, lengths, panels, edges):
    if len(parts) != len(targets):
        return dict.fromkeys(TESTS, 0)
    z = np.zeros((len(TESTS), len(parts), len(parts)), dtype=np.int8)
    for i, a in enumerate(parts):
        freq = [x[2] for x in a.values()]
        u = min(a, key=lambda k: freq.count(a[k][2]))
        for j, b in enumerate(targets):
            if len(a) != len(b):
                continue
            for v in b:
                if a[u][2] != b[v][2]:
                    continue
                m = rooted(a, b, u, v)
                if m is None:
                    continue
                z[:, i, j] |= agreement(a, b, m, lengths, panels, edges)
    return {k: int(bottleneck(t) > 0) for k, t in zip(TESTS, z, strict=True)}


def assess(i, items, get, cases, texts, ref):
    history, old = items
    draw, grade, sig = get(i)
    if (
        sig != history["input"]
        or old["parents"][0] != sig["grade8"]
        or any(cases[i - 1][k] != ref[k] for k in ("design_id", "garment_id", "images"))
    ):
        raise ValueError("Wrong output")
    gt, graph = base.reference(ref)
    targets, gi = components(gt, expected(gt, graph))
    result = {}
    for arm, main, other in (("geometry", prev.G, prev.P), ("program", prev.P, prev.G)):
        prior = old["scores"][main]
        if not prior["oriented"]:
            continue
        p = base.parse_output(texts[arm][i - 1], arm)[0]
        links = grade["proof"][arm]["initial"]
        geom, _, _ = directed.address(p, gt, links)
        panels = {x: y for x, y, _ in directed.metrics.match_panels(p, gt)["pairs"]}
        for k in POLICIES:
            if not k.startswith(arm + "_"):
                continue
            policy = k.split("_")[1]
            q, ops = base.reconstruct(p, draw["drawings"][arm]["variants"], policy)
            marks = {
                pair(*o[1:3]): (o[0], tuple(o[1]), o[3] if len(o) > 3 else None, None)
                for o in ops
            }
            if len(marks) != len(q.stitches):
                raise ValueError("Incomplete predictions")
            parts, qi = components(q, marks)
            lengths = {v: q.edge(u).length() for u, v in qi.items()}
            edges = {qi[u]: gi[v] for u, v in geom.items()}
            z = possible(parts, targets, lengths, panels, edges)
            hist = old["scores"][k]
            own = int(all(base.residual(q, o) <= 3 for o in ops))
            cut = grade["results"][k]["t1_fail"]
            optimistic = z["together"] * own * (1 - cut)
            if not (
                z["signed"]
                and z["edges"] == hist["complete"]
                and hist["own"] == own
                and hist["full_rule"] <= z["commands"]
                and hist["verified"] <= z["residual"]
                and hist["joint"] <= optimistic
            ):
                raise ValueError(f"Inconsistent projection {i} {k} {z}")
            result[k] = {
                **z,
                "optimistic": optimistic,
                "own": own,
                "cut": cut,
                "verified": hist["verified"],
                "joint": hist["joint"],
                "complete": prior["complete"],
                "exact": prior["exact"],
                "discordant": int(
                    not prior["complete"] and old["scores"][other]["verified"]
                ),
                "unseen": old["unseen"],
            }
    return {"scores": result}


def tables(rows):
    totals = []
    for k in POLICIES:
        allrows = [r["scores"][k] for r in rows if k in r["scores"]]
        for subset in (
            "signed",
            "complete",
            "missing",
            "discordant",
            "other",
            "unseen",
        ):
            v = [
                r
                for r in allrows
                if (
                    not r["complete"]
                    and (
                        subset == "missing" or subset == "other" and not r["discordant"]
                    )
                )
                or r.get(subset, 0)
            ]
            totals.append(
                {
                    "arm": k,
                    "subset": subset,
                    "n": len(v),
                    **{m: sum(r[m] for r in v) for m in allrows[0]},
                }
            )
    x = [
        r
        for r in totals
        if r["arm"] in (prev.G, prev.P) and r["subset"] == "discordant"
    ]
    n = sum(r["n"] for r in x)
    if n != 12:
        raise ValueError("Unexpected cases")
    ok = sum(r["residual"] for r in x)
    return {
        "paired8_signed_residual.csv": totals,
        "paired8_signed_decision.csv": [
            {"n": n, "residual": ok, "next": "assignment" if 2 * ok >= n else "motion"}
        ],
    }


def run(root, val, addr, refs, full, published):
    hashes, get, _, cases, texts, refs_data = base.load_sources(val, addr, refs)
    cfg = read(root / prev.STUDY / "protocol.json")
    if cfg["code"] != digest(Path(prev.__file__)):
        raise ValueError("Changed previous study")
    tag = {
        "code": digest(Path(__file__)),
        "refs": digest(refs),
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "hashes": hashes,
        "validation": base.DEVELOPMENT,
        "modules": [
            digest(Path(x.__file__))
            for x in (prev, store, directed, directed.geom, directed.metrics)
        ],
        "helpers": signature(
            (
                "paired8_transfer",
                "audit_ordered_instructions",
                "audit_ordered_bundles",
                "score_rule_recovery",
                "score_stitch_program",
                "grade_stitch_addresses",
                "repair_rectangular_panels",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: assess(i, items, get, cases, texts, refs_data[i - 1]),
        tables,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "addr", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
