"""Bound directional errors across all type-optimal cyclic assignments."""

import argparse
import json
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.structure import contact_inventory as m

RECEIPT = "f98f169b7269cadf924f9fb62764940035ccbb20b7047103fe247cdeb7108a58"
TYPES = tuple(permutations(m.KINDS, 2))


def choices(parts, targets):
    options = {}
    for i, a in enumerate(parts):
        for j, b in enumerate(targets):
            costs = set()
            for v in b:
                z = m.dist.extend(a, b, min(a), v)
                if z is None:
                    continue
                errors = [
                    (a[x][3][0], b[y][3][0])
                    for x, y in z.items()
                    if a[x][1] is not None and x < a[x][1] and a[x][3][0] != b[y][3][0]
                ]
                costs.add(tuple(errors.count(pair) for pair in TYPES))
            if costs:
                options[i, j] = costs
    return options


def limits(options, n, seams, errors):
    # The secondary count spans at most 'seams' per complete assignment.
    scale = 1 + seams
    bounds = []
    for ids in [
        *((j,) for j in range(len(TYPES))),
        *(
            tuple(j for j, (a, b) in enumerate(TYPES) if kind in (a, b))
            for kind in m.KINDS
        ),
    ]:
        pair = []
        for sign in (1, -1):
            w = np.full((n, n), np.inf)
            for k, values in options.items():
                w[k] = min(
                    scale * sum(v) + sign * sum(v[j] for j in ids) for v in values
                )
            cost = int(w[linear_sum_assignment(w)].sum())
            pair.append(sign * (cost - errors * scale))
        if not 0 <= pair[0] <= pair[1] <= errors:
            raise ValueError("Bad extrema")
        bounds.append(pair)
    return bounds


def analyze(row, grade, ref):
    target = m.rings(
        m.annotated(
            m.structure(json.loads(ref["geometry_text"])),
            truth=m.expected(*m.reference(ref)),
        ),
        True,
    )
    err = row["keep"]["address"]
    candidates = []
    for k, z in row["scores"].items():
        if z["address"] != err:
            continue
        q = grade["plans"][k]["partners"]
        parts = m.rings(m.annotated(m.named(q), ops=q["operations"]), True)
        candidates.append(
            limits(choices(parts, target), len(parts), z["stitches"], err)
        )
    if not candidates:
        raise ValueError("No optimal candidate")
    return [
        (min(v[0] for v in items), max(v[1] for v in items))
        for items in zip(*candidates, strict=True)
    ]


def run(features, root, paired, refs, published):
    m.private(root)
    archive = m.g.graphs.verify(root / m.STUDY, RECEIPT)
    prev = m.g.graphs.verify(root / m.g.STUDY, m.prior.RECEIPT)
    for t, stamp in (
        (archive, m.protocol(features, paired, refs)),
        (prev, m.g.protocol(features, paired, refs)),
    ):
        if m.read(t[0] / "protocol.json") != stamp:
            raise ValueError("Wrong source")
    raw = []
    results = []
    for i, ref in enumerate(m.cohort(paired, refs), 1):
        row = m.checked(*archive, i)
        raw.append(row)
        if row["input"][0] != prev[1][f"case_{i:03d}.json"]:
            raise ValueError("Changed prediction")
        if row.get("keep"):
            results.append(analyze(row, m.checked(*prev, i), ref))
    for name, table in m.tables(raw).items():
        if m.render(table) != (archive[0] / "all" / name).read_bytes() or (
            published and m.render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Inventory drift")
    data = []
    labels = [*TYPES, *((k, "either") for k in m.KINDS)]
    for (predicted, target), values in zip(
        labels, zip(*results, strict=True), strict=True
    ):
        low, high = zip(*values, strict=True)
        data.append(
            {
                "predicted": predicted,
                "target": target,
                "n": len(values),
                "minimum": sum(low),
                "maximum": sum(high),
                "necessary": sum(v > 0 for v in low),
                "possible": sum(v > 0 for v in high),
            }
        )
    blob = m.render(data)
    if published and blob != Path("reports/contact_type_bounds.csv").read_bytes():
        raise ValueError("Confusion drift")
    print(blob.decode("ascii"), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
