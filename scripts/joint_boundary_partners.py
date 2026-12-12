"""Select panel masks and mask-dependent partners together using image scores and training counts."""

import argparse
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from condition_image_pairs import WEIGHT, active_masks
from decode_image_incidence import Decoder, ports, refs
from predict_stitch_program import digest, read, record_json
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

MODES = ("image", "conditional", "centered")
TOP = 4
PRESENT = 0.2


class History:
    def __init__(self, labels):
        if not np.logical_or(labels == 0, labels == 1).all():
            raise ValueError("Not binary")
        self.bits = [
            int.from_bytes(row.tobytes(), "little")
            for row in np.packbits(labels.astype(bool), axis=0).T
        ]

    def posterior(self, a, b, j, p):
        both = self.bits[a] & self.bits[b]
        return ((both & self.bits[j]).bit_count() + WEIGHT * p) / (
            both.bit_count() + WEIGHT
        )


def pool(d, prior, p):
    lookup = {k: j for j, k in enumerate(d.v)}
    masks = set()
    names = {x for x, j in d.names.items() if p[j] >= PRESENT}
    for kind in ("joint", "retrieve"):
        g = prior[kind]
        if g["status"] != "ok":
            raise ValueError("Missing frozen proposal")
        names.update(g["sizes"])
        masks.update(lookup[k] for k in active_masks(g) if k[0] == "mask")
    for x in names:
        masks.update(sorted(d.masks[x], key=lambda j: -p[j])[:TOP])
    return sorted(masks)


def problem(d, hist, p, masks):
    scores = d.scores(p)
    keys = []
    columns = []
    values = []
    incidence = defaultdict(list)
    rows = {}
    upper = []
    lower = []

    def row(k, lo, hi):
        if k not in rows:
            rows[k] = len(rows)
            upper.append(hi)
            lower.append(lo)
        return rows[k]

    for a in masks:
        mask = d.v[a]
        name = d.names[mask[1]]
        col = [(row(("name", name), 0, 1), 1)]
        for v in ports(mask):
            incidence[v].append(a)
            col.append((row((a, v), 0, 0), 1))
        keys.append((name, a))
        columns.append(col)
        values.append([scores[name] + scores[a]] * 3)
    for j in d.links:
        x, y = refs(d.v[j])
        for a in incidence[x]:
            for b in incidence[y]:
                if (x[0] == y[0]) != (a == b):
                    continue
                z = hist.posterior(a, b, j, p[j])
                keys.append((j,))
                columns.append([(rows[a, x], -1), (rows[b, y], -1)])
                values.append([scores[j], d.weights[j] * z, d.weights[j] * (z - 0.5)])
    i, j, x = zip(
        *((i, j, v) for j, c in enumerate(columns) for i, v in c), strict=True
    )
    mat = csr_matrix((x, (i, j)), shape=(len(rows), len(columns)))
    return keys, np.array(values, dtype=float), LinearConstraint(mat, lower, upper)


def solve(d, keys, scores, linear):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected:.*threads"
        )
        result = milp(
            -scores,
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=linear,
            options={
                "threads": 1,
                "mip_rel_gap": 1e-7,
                "node_limit": 2000,
                "time_limit": 12,
            },
        )
    if not result.success:
        return {"status": "search_failed", "solver_code": int(result.status)}, None
    bits = np.rint(result.x).astype(int)
    lhs = linear.A @ bits
    if (
        np.any(lhs < linear.lb)
        or np.any(lhs > linear.ub)
        or abs(scores @ bits + result.fun) > 1e-5
    ):
        raise ValueError("Nonintegral output")
    active = [j for col in np.flatnonzero(bits) for j in keys[col]]
    if len(set(active)) != len(active) or (d.matrix[:, active].sum(axis=1) != 0).any():
        raise ValueError("Invalid mask-link assignment")
    return d.graph(active, "joint"), float(scores @ bits)


def solve_case(d, hist, p, prior):
    masks = pool(d, prior, p)
    keys, values, linear = problem(d, hist, p, masks)
    scores = d.scores(p)
    lookup = {k: j for j, k in enumerate(d.v)}
    old = prior["joint"]
    active = [lookup[k] for k in active_masks(old)]
    active.extend(lookup[("seam", *a, *b, f)] for a, b, f in old["stitches"])
    original = float(scores[active].sum())
    result = {
        "rank": prior["rank"],
        "masks": len(masks),
        "variables": len(keys),
        "baseline": original,
        "objectives": {},
    }
    for index, mode in enumerate(MODES):
        g, value = solve(d, keys, values[:, index], linear)
        if mode == "image" and value is not None and abs(value - original) > 2e-5:
            raise ValueError("Unconditional optimum does not reproduce original score")
        result[mode] = g
        result["objectives"][mode] = value
    return result


def run(fit, graphs, out, pilot):
    model = read(fit / "protocol.json")
    cfg = read(graphs / "protocol.json")
    if (
        model["pilot"]
        or cfg["pilot"]
        or cfg["fit"] != digest(fit / "protocol.json")
        or cfg["graphs"] != digest(graphs / "graphs.json")
        or any(
            model["files"][k] != digest(fit / k) for k in ("inventory.npy", "prob.npy")
        )
    ):
        raise ValueError("Different inputs")
    d = Decoder(model["vocabulary"])
    probs = np.load(fit / "prob.npy", allow_pickle=False)
    hist = History(np.load(fit / "inventory.npy", allow_pickle=False))
    base = read(graphs / "graphs.json")
    if len(base) != 500 or probs.shape != (500, len(d.v)):
        raise ValueError("Expected full development inputs")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": digest(graphs / "protocol.json"),
            "decoder": digest(Path(__file__).with_name("decode_image_incidence.py")),
            "weight": WEIGHT,
            "top": TOP,
            "present": PRESENT,
        },
    )
    n = 8 if pilot else 500
    counts = dict.fromkeys(MODES, 0)
    for i in range(1, n + 1):
        if base[i - 1]["rank"] != i:
            raise ValueError("Wrong order")
        path = out / f"case_{i:03d}.json"
        if not path.exists():
            record_json(path, solve_case(d, hist, probs[i - 1], base[i - 1]))
        r = read(path)
        if r["rank"] != i:
            raise ValueError("Changed rank")
        for m in MODES:
            counts[m] += int(r[m]["status"] == "ok")
        if i % 20 == 0:
            print(i, counts, flush=True)
    print("complete", n, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "graphs", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pilot", action="store_true")
    run(**vars(parser.parse_args()))
