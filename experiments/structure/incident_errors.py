"""Find a single directed-error witness per generated sewing order."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audit_seam_menus import maps
from predict_stitch_program import digest, read
from scipy.optimize import linear_sum_assignment

from experiments.structure import grade_layout_reader as base

ordered = base.ordered
store = base.draw.store
SPEC = Path("docs/incident-errors.md")
STUDY = "incident_errors"
ARMS = ("height", "both")
STATS = ["order", "side", "full", "seams", "bad", "donor", "amount", "pairs", "one_seam", "one_pair", "common", "connected", "self", "single", "parallel"]
TYPES = ("seam_equal", "ease", "gather")


def pair(x, y):
    return tuple(sorted((x[0], y[0])))


def errors(a, b, mapping):
    wrong = []
    amount = 0
    for x, t in sorted(mapping.items()):
        _, y, _, p = a[x]
        if y is None or x > y:
            continue
        q = b[t][3]
        level = ordered.quality(p, q)
        if level < 3:
            wrong.append((x, y, p[0], q[0]))
        elif level == 3:
            amount += 1
    return wrong, amount


def witness(parts, targets, n):
    if len(parts) != len(targets):
        return None
    mat = np.full((len(parts), len(parts)), np.inf)
    options = {}
    for i, a in enumerate(parts):
        for j, b in enumerate(targets):
            for m in maps(a, b):
                e, k = errors(a, b, m)
                z = len({pair(x, y) for x, y, _, _ in e})
                value = (len(e) * (n + 1) + z) * (n + 1) + k
                if value < mat[i, j]:
                    mat[i, j] = value
                    options[i, j] = (e, k)
    try:
        assignment = linear_sum_assignment(mat)
    except ValueError:
        return None
    rows = [options[key] for key in zip(*assignment, strict=True)]
    return [s for e, _ in rows for s in e], sum(k for _, k in rows)


def profile(seams, wrong, amount):
    sizes = Counter(pair(x, y) for x, y, _ in seams)
    graph = {pair(x, y) for x, y, _, _ in wrong}
    result = Counter(
        order=1,
        side=int(not wrong),
        full=int(not wrong and not amount),
        seams=len(seams),
        bad=len(wrong),
        amount=amount,
        pairs=len(graph),
        one_seam=int(len(wrong) == 1),
        one_pair=int(len(graph) == 1),
    )
    if graph:
        nodes = [set(g) for g in sorted(graph)]
        result["common"] = int(bool(set.intersection(*nodes)))
        found = nodes[0].copy()
        while True:
            more = found.union(*(t for t in nodes if found & t))
            if found == more:
                break
            found = more
        result["connected"] = int(found == set.union(*nodes))
    for x, y, p, q in wrong:
        a, b = pair(x, y)
        result["donor"] += int(p == q)
        result[p + "_" + q] += 1
        result["self" if a == b else "single" if sizes[a, b] == 1 else "parallel"] += 1
    return dict(result)


def evaluate(items, sig, ref):
    h, d, g = items
    if (
        h["rank"] != g["rank"]
        or d["rank"] != h["rank"]
        or d["input"][base.draw.HEIGHT] != sig[base.draw.HEIGHT]
        or any(g["input"][k] != sig[k] for k in (base.draw.HEIGHT, base.draw.STUDY))
    ):
        raise ValueError("Mismatched designs")
    p = h["plans"]["height"]
    data = ordered.named(p)
    target = ordered.annotated(
        ordered.structure(json.loads(ref["geometry_text"])),
        truth=ordered.expected(*ordered.reference(ref)),
    )
    truth = ordered.rings(target, True)
    out = {}
    for m, ops in (("height", p["operations"]), ("both", d["commands"]["both"])):
        parts = ordered.rings(ordered.annotated(data, ops=ops), True)
        v = witness(parts, truth, len(ops))
        z = {} if v is None else profile(data[1], *v)
        hist = g["scores"][m]
        if z.get("side", 0) != hist["side"] or z.get("full", 0) != hist["signed"]:
            raise ValueError("Previous outcome drift")
        out[m] = {"summary": z, "witness": v}
    return {**{k: g[k] for k in ("group", "unseen", "novel")}, "scores": out}


def tables(rows):
    scores = []
    confusion = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Population changed")
        for m in ARMS:
            c = Counter()
            for row in seq:
                c.update(row["scores"][m]["summary"])
            scores.append(
                {"group": group, "arm": m, "n": n, **{k: c[k] for k in STATS}}
            )
            for x in TYPES:
                for y in TYPES:
                    confusion.append(
                        {
                            "group": group,
                            "arm": m,
                            "pred": x,
                            "target": y,
                            "count": c[x + "_" + y],
                        }
                    )
    return {
        "incident_errors_scores.csv": scores,
        "incident_errors_confusion.csv": confusion,
    }


def run(root, paired, refs, full, published):
    prev = read(root / base.STUDY / "protocol.json")
    if (
        prev["code"] != digest(Path(base.__file__))
        or prev["refs"] != digest(refs)
        or prev["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Inputs changed")
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "paired": prev["paired"],
        "refs": prev["refs"],
        "archives": {
            base.draw.HEIGHT: prev["archives"][base.draw.HEIGHT],
            base.draw.STUDY: "a5f997aef7b80ef16a7b4d7486660bd067a40c8cd0ce8c37f0ed192247ca5e26",
            base.STUDY: "af94de828173a0e67729f17bab6891d11c3751634c592c8f83c27e04175294d6",
        },
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    cohort = ordered.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, cohort[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
