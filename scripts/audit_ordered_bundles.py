"""Check joint versus independent operation choices on fixed cyclic sewing graphs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audit_ordered_instructions import STAGES, annotated, bottleneck, quality, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_regional_programs import ARMS, FIT
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from repeat_typed_grade import ALL
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from typed_capacity import catalog, decode

TESTS = ("emitted", "bundle", "independent")


def rooted(a, b, root, target):
    mapping = {}
    used = set()
    stack = [(root, target)]
    while stack:
        x, y = stack.pop()
        if x in mapping:
            if mapping[x] != y:
                return None
            continue
        if y in used or a[x][2] != b[y][2]:
            return None
        used.add(y)
        mapping[x] = y
        stack.append((a[x][0], b[y][0]))
        if a[x][1] is not None:
            stack.append((a[x][1], b[y][1]))
    if len(mapping) != len(a) or len(used) != len(b):
        raise ValueError("Partial component")
    return mapping


def agreement_levels(a, b, mapping, options):
    emitted = 4
    independent = 4
    bundles = {}
    for u, v in mapping.items():
        mate = a[u][1]
        if mate is None or u > mate:
            continue
        dest = b[v][3]
        emitted = min(emitted, quality(a[u][3], dest))
        values = [quality(mark, dest) for mark in options[u]]
        k = (u[0], mate[0])
        independent = min(independent, max(values))
        prev = bundles.get(k, [4] * len(values))
        bundles[k] = [min(i, j) for i, j in zip(prev, values, strict=True)]
    best = min((max(z) for z in bundles.values()), default=4)
    if not emitted <= best <= independent:
        raise ValueError("Selected vector is missing")
    return emitted, best, independent


def levels(a, b, options):
    if len(a) != len(b):
        return (0, 0, 0)
    matrix = np.zeros((3, len(a), len(b)), dtype=np.int8)
    for i, p in enumerate(a):
        counts = Counter(x[2] for x in p.values())
        root = min(p, key=lambda x: counts[p[x][2]])
        for j, q in enumerate(b):
            if len(p) != len(q) or counts != Counter(x[2] for x in q.values()):
                continue
            for target in q:
                if p[root][2] != q[target][2]:
                    continue
                mapping = rooted(p, q, root, target)
                if mapping is not None:
                    matrix[:, i, j] = np.maximum(
                        matrix[:, i, j], agreement_levels(p, q, mapping, options)
                    )
    return tuple(bottleneck(m) for m in matrix)


def options_for(v, bank):
    out = {}
    for (a, b), (_, _, choices) in decode(v, bank).items():
        for u in (a, b):
            out[u] = [
                (z[0], tuple(z[1]) == u, z[3] if len(z) > 3 else None, None)
                for z in choices
            ]
    return out


def evaluate(ref, base, rep, draw, old, bank):
    target = rings(
        annotated(
            structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
        ),
        True,
    )
    plans = {
        k + "_" + s: (base["plans"] if s == ALL[0] else rep["plans"][s])[k]
        for s in ALL
        for k in ARMS
    }
    plans.update({"regional_" + k: draw["plans"][k] for k in ARMS})
    if set(plans) != set(old["results"]):
        raise ValueError("Different membership")
    result = {}
    for name, v in plans.items():
        prev = old["results"][name]["sewn"]
        if not prev:
            result[name] = [0, 0, 0]
            continue
        code = "mode" if "marginal" in name else "operations"
        src = rings(annotated(shape(v["actions"]), ops=v[code]), True)
        z = levels(src, target, options_for(v, bank))
        if z[0] != prev or not z[0] <= z[1] <= z[2]:
            raise ValueError("Different ordered feasibility")
        result[name] = list(z)
    return result


def tables(rows, first):
    table = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Changed support")
        if not g:
            continue
        keys = list(g[0]["results"])
        pools = {k: [k] for k in keys}
        pools.update(previous=keys[:9], regional=keys[9:], union=keys)
        for name, items in pools.items():
            best = np.array(
                [[max(r["results"][k][j] for k in items) for j in range(3)] for r in g]
            )
            data = {
                t + "_" + s: int(sum(best[:, j] >= h))
                for j, t in enumerate(TESTS)
                for h, s in enumerate(STAGES, 1)
            }
            table.append(dict(support=tag, method=name, n=len(g), **data))
    return {"orderedbundle_scores.csv": table}


def run(root, paired, refs, first, published):
    private(root)
    orig = root / "ordered_instructions"
    meta, idx = inputs(orig, "all", "audit_ordered_instructions")
    sources = {
        "typed_draw": "plan_typed_links",
        "typed_repeat_draw": "repeat_typed_draw",
        "regional_draw": "decode_regional_programs",
    }
    files = {k: inputs(root / k, "all", s)[1] for k, s in sources.items()}
    fit = root / "regional_fit/all/done.json"
    if not (
        all(digest(root / k / "all/done.json") == meta["inputs"][k] for k in sources)
        and digest(refs) == meta["refs"]
        and digest(paired / "paired.json") == meta["paired"]
        and digest(fit) == FIT
        and meta["plan"] == digest(Path("docs/ordered-instructions.md"))
    ):
        raise ValueError("Drifted inputs")
    record = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "typed_capacity",
                "score_anonymous_beam",
                "score_rule_recovery",
                "read_bundle_roles",
                "score_coupled_images",
                "stitch_topology",
                "decode_regional_programs",
                "marginal_draw",
            )
        ),
        "plan": digest(Path("docs/ordered-bundles.md")),
        "origin": digest(orig / "all/done.json"),
        "fit": FIT,
    }
    bank = catalog(read(fit))
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        base, rep, draw = [checked(root / k, files[k], i) for k in sources]
        old = checked(orig, idx, i)
        if [old["input"][j] for j in (0, 1, 3)] != [files[k][name] for k in sources]:
            raise ValueError("Different designs")
        rows.append(
            {
                "rank": i,
                "input": idx[name],
                "unseen": old["unseen"],
                "novel": old["novel"],
                "results": evaluate(truth[i - 1], base, rep, draw, old, bank),
            }
        )
        if i % 100 == 0:
            print(i, flush=True)
    out = root / "ordered_bundles"
    data = tables(rows, first)
    if not published:
        seal(out, record, rows, first, data)
    part = "first" if first else "all"
    check, saved = inputs(out, part, Path(__file__).stem)
    if check != record:
        raise ValueError("Changed audit")
    for r in rows:
        if checked(out, saved, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed case")
    for k, table in data.items():
        path = out / part / k
        if (
            render(table) != path.read_bytes()
            or published
            and render(table) != Path("reports", k).read_bytes()
        ):
            raise ValueError("Different summary")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
