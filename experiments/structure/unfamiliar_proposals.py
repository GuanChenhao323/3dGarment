"""Compare signed graph coverage and relaxed panel support on two sealed proposals."""

import argparse
from pathlib import Path

import numpy as np
from audit_sewn_order import levels
from predict_stitch_program import digest, read
from scipy.optimize import linear_sum_assignment

from experiments.structure import grade_paired_proposals as old
from experiments.structure import paired8_signed_residual as signed

draw = old.draw
geom = signed.directed.geom
SPEC = Path("docs/unfamiliar-proposals.md")
STUDY = "unfamiliar_proposals"
ARCH = {
    old.STUDY: "46262376305a7bf7f53ab992a02b5f445558d1d03e64336e5f66eb25941d5264",
    **draw.ARCH,
    draw.STUDY: "fb6c6273faf7d4c649d6be19dd24c0bf0a5ed190895666a6ca02687d5b3ceef2",
}
RELAX = ("slots", "flip", "kind", "side", "amount")
INTACT = (
    "valid",
    "both",
    "incidence",
    "sewn_order",
    "oriented",
    "exact",
    "commands",
    "residual",
    "together",
    "optimistic",
    "complete",
    "full_rule",
    "t2",
    "verified",
    "joint",
)
COHORTS = (("all", 500), ("unseen", 111), ("familiar_graph", 69), ("novel", 42))


def structure(p):
    position = {
        k: {e: i for i, e in enumerate(geom.cycle(t))} for k, t in p.panels.items()
    }

    def addr(x):
        return x[0], position[x[0]][x[1]]

    return {k: len(v) for k, v in position.items()}, [
        (addr(s.a), addr(s.b), int(s.flip)) for s in p.stitches
    ]


def panels(p, labels):
    keys, _, mate = geom.system(p)
    seq = []
    for cycle in keys.values():
        row = []
        for a in cycle:
            b, f = mate[a]
            k, donor, value, length = labels[signed.pair(a, b)]
            row.append((f, (k, a == donor, value, length)))
        seq.append(row)
    return seq


def depth(a, b):
    if len(a) != len(b):
        return 0
    if not a:
        return len(RELAX)
    best = 1
    for i in range(len(a)):
        c = a[i:] + a[:i]
        if any(x[0] != y[0] for x, y in zip(c, b, strict=True)):
            continue
        best = max(
            best, 1 + min(signed.quality(x[1], y[1]) for x, y in zip(c, b, strict=True))
        )
        if best == len(RELAX):
            break
    return best


def deficits(source, target):
    mat = np.array([[depth(a, b) for a in source] for b in target], dtype=int)
    result = {}
    for d, k in enumerate(RELAX, 1):
        ok = mat >= d
        result[k] = len(target) - int(ok[linear_sum_assignment(~ok)].sum())
    return result


def inspect(p, ops, grade, shape, truth):
    out = dict.fromkeys(INTACT, 0)
    if p is None:
        if not grade["rejected"]:
            raise ValueError("Missing candidate")
        return out, []
    labels = {
        signed.pair(*o[1:3]): (o[0], tuple(o[1]), o[3] if len(o) > 3 else None, None)
        for o in ops
    }
    if grade["rejected"] or len(labels) != len(p.stitches):
        raise ValueError("Changed commands")
    a = levels(structure(p), shape)
    parts, idx = signed.components(p, labels)
    lengths = {v: p.edge(u).length() for u, v in idx.items()}
    b = signed.possible(parts, truth, lengths, {}, {})
    if a["oriented"] != b["signed"]:
        raise ValueError("Signed oracle mismatch")
    for k in out:
        if k in grade:
            out[k] = grade[k]
        elif k in a:
            out[k] = a[k]
        elif k in b:
            out[k] = b[k]
    own = int(bool(ops) and all(old.base.residual(p, o) <= 3 for o in ops))
    if own != grade["own"]:
        raise ValueError("Changed execution")
    out["optimistic"] = out["together"] * own * (1 - grade["cut"])
    return out, panels(p, labels)


def evaluate(i, items, sig, get, texts, cases, ref):
    result, first, second, proposal = items
    obj, _, ids = get(i)
    if (
        proposal["input8"] != ids["draw8"]
        or result["input"][draw.STUDY] != sig[draw.STUDY]
        or any(proposal["input"][k] != sig[k] for k in draw.ARCH)
        or any(cases[i - 1][k] != ref[k] for k in ("images", "design_id", "garment_id"))
    ):
        raise ValueError("Input mismatch")
    gt, relations = old.base.reference(ref)
    expected = signed.expected(gt, relations)
    target = panels(gt, expected)
    shape = structure(gt)
    truth, _ = signed.components(gt, expected)
    output = {}
    for (family, (s, a)), plan, key in zip(
        draw.PAIRS.items(), (first, second), ("predicted", "lookup"), strict=True
    ):
        left = plan["entries"][plan["owners"][s]]
        x = left["drawing"]["geometry"]
        p = old.base.parse_output(draw.compact(x), "geometry")[0]
        name = "height_predicted" if s == "height" else "direct_mode"
        q = draw.restore(p, **left["solutions"][name]["step"])
        ops = draw.expand(x, left["rules"][name])
        z = obj["drawings"][a]
        other = (None, None)
        if "invalid" not in z:
            orig = old.base.parse_output(texts[a][i - 1], a)[0]
            other = old.base.reconstruct(
                orig, z["variants"], "emitted" if a == "program" else "procedure"
            )
        seq = result["pairs"][family][key]["values"]
        hits = []
        sources = []
        for t, g in zip(((q, ops), other), seq, strict=True):
            h, u = inspect(*t, g, shape, truth)
            hits.append(h)
            sources.append(u)
        pool = sources[0] + sources[1]
        loss = [deficits(u, target) for u in (*sources, pool)]
        for h, l in zip(hits, loss[:2], strict=True):
            if (h["commands"] and l["amount"]) or (h["oriented"] and l["flip"]):
                raise ValueError("Not a relaxation")
        output[family] = {"hits": hits, "missing": loss}
    return {
        "panels": len(target),
        "unseen": result["unseen"],
        "novel": result["novel"],
        "familiar_graph": int(result["unseen"] and not result["novel"]),
        "results": output,
    }


def tables(rows):
    support = []
    relax = []
    for tag, n in COHORTS:
        subset = [r for r in rows if tag == "all" or r[tag]]
        if len(subset) != n:
            raise ValueError("Changed denominator")
        for name in draw.PAIRS:
            seq = [r["results"][name] for r in subset]
            prefix = {"group": tag, "family": name, "n": n}
            for k in INTACT:
                v = np.array([[u[k] for u in r["hits"]] for r in seq])
                support.append(
                    {
                        **prefix,
                        "metric": k,
                        "spatial": int(v[:, 0].sum()),
                        "auto": int(v[:, 1].sum()),
                        "common": int(v.min(1).sum()),
                        "either": int(v.max(1).sum()),
                    }
                )
            for k in RELAX:
                z = np.array([[u[k] for u in r["missing"]] for r in seq])
                lack = z[:, 2]
                if any(lack > z[:, :2].min(1)):
                    raise ValueError("Lost panel")
                relax.append(
                    {
                        **prefix,
                        "metric": k,
                        "spatial": int(sum(z[:, 0] == 0)),
                        "auto": int(sum(z[:, 1] == 0)),
                        "either": int(sum(z[:, :2].min(1) == 0)),
                        "pool": int(sum(lack == 0)),
                        "one": int(sum(lack == 1)),
                        "many": int(sum(lack >= 2)),
                        "missing": int(sum(lack)),
                        "panels": sum(x["panels"] for x in subset),
                    }
                )
    return {"proposal_intact.csv": support, "proposal_panel_pool.csv": relax}


def run(root, val, adr, refs, full, published):
    hashes, get, _, cases, texts, pop = old.base.load_sources(val, adr, refs)
    parent = read(root / old.STUDY / "protocol.json")
    if parent["sources"] != hashes or parent["references"] != digest(refs):
        raise ValueError("Different inputs")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCH,
        "sources": hashes,
        "refs": digest(refs),
        "helpers": [digest(Path(m.__file__)) for m in (old, draw, signed, geom)],
        "structure": old.base.signature(
            (
                "audit_sewn_order",
                "audit_ordered_instructions",
                "stitch_topology",
                "free_boundary_lengths",
            )
        ),
    }

    def process(i, items, sig):
        return evaluate(i, items, sig, get, texts, cases, pop[i - 1])

    if full:
        old.store.old.base.check(root / STUDY, "first")
    old.store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("--full", "--published"):
        cli.add_argument(k, action="store_true")
    run(**vars(cli.parse_args()))
