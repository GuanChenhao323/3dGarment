"""Decode a garment graph from image scores alone. No validation labels or coordinates."""

import argparse
import warnings
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
from predict_stitch_program import digest, read, record_json
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

MODES = ("retrieve", "sequential", "joint")


def refs(key):
    _, x, i, y, j, _ = key
    return (x, i), (y, j)


def ports(mask):
    return [(mask[1], i) for i, b in enumerate(mask[2:]) if b]


class Decoder:
    def __init__(self, vocab):
        self.v = [tuple(k) for k in vocab]
        self.names = {key[1]: j for j, key in enumerate(self.v) if key[0] == "name"}
        self.masks = defaultdict(list)
        self.links = []
        self.sizes = defaultdict(lambda: 1)
        rows = defaultdict(dict)
        for name, j in self.names.items():
            rows[(name, -1)][j] = -1
        for j, key in enumerate(self.v):
            if key[0] == "mask":
                x = key[1]
                self.masks[x].append(j)
                self.sizes[x] = max(self.sizes[x], len(ports(key)))
                rows[(x, -1)][j] = 1
                for v in ports(key):
                    rows[v][j] = 1
            elif key[0] == "seam":
                self.links.append(j)
                for v in refs(key):
                    rows[v][j] = -1
            elif key[0] != "name":
                raise ValueError("Bad factor")
        if set(self.names) != set(self.masks) or not self.links:
            raise ValueError("Empty roster")
        # Each active slot has one partner. Each present name has one boundary.
        rows = list(rows.values())
        entries = [(i, j, c) for i, r in enumerate(rows) for j, c in r.items()]
        i, j, v = zip(*entries)
        self.matrix = csr_matrix((v, (i, j)), shape=(len(rows), len(self.v)))
        self.eq = LinearConstraint(self.matrix, 0.0, 0.0)
        self.weights = np.zeros(len(self.v))
        for name, indices in self.masks.items():
            self.weights[indices] = 0.5
        for j in self.links:
            self.weights[j] = 0.5 * sum(1 / self.sizes[x] for x, i in refs(self.v[j]))

    def scores(self, prob):
        if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
            raise ValueError("Bad probabilities")
        s = prob * self.weights
        for j in self.names.values():
            s[j] = 1.5 * prob[j] - 1
        return s

    def sequential(self, s):
        active = set()
        for x, j in self.names.items():
            k = max(self.masks[x], key=lambda t: s[t])
            if s[j] + s[k] > 0:
                active.update([j, k])
        eligible = {
            v for j in active if self.v[j][0] == "mask" for v in ports(self.v[j])
        }
        g = nx.Graph()
        for j in self.links:
            a, b = refs(self.v[j])
            if (
                a in eligible
                and b in eligible
                and (not g.has_edge(a, b) or g[a][b]["weight"] < s[j])
            ):
                g.add_edge(a, b, weight=s[j], index=j)
        for a, b in nx.max_weight_matching(g):
            active.add(g[a][b]["index"])
        return sorted(active)

    def joint(self, s):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected:.*threads"
            )
            result = milp(
                -s,
                integrality=1,
                bounds=Bounds(0, 1),
                constraints=self.eq,
                options={"threads": 1, "mip_rel_gap": 1e-7, "node_limit": 2000},
            )
        if not result.success:
            return None
        active = np.rint(result.x).astype(int)
        if (self.matrix @ active).any() or abs(s @ active + result.fun) > 1e-5:
            raise ValueError("Invalid integer solution")
        return np.flatnonzero(active).tolist()

    def graph(self, active, mode):
        if active is None:
            return {"status": "search_failed"}
        selected = [self.v[i] for i in sorted(active)]
        sizes = {k[1]: len(k) - 2 for k in selected if k[0] == "mask"}
        flags = {v for k in selected if k[0] == "mask" for v in ports(k)}
        links = [[*map(list, refs(k)), int(k[-1])] for k in selected if k[0] == "seam"]
        ends = [tuple(v) for a, b, _ in links for v in (a, b)]
        if (
            len(set(ends)) != len(ends)
            or not set(ends) <= flags
            or (mode != "sequential" and set(ends) != flags)
        ):
            raise ValueError("Broken assignment")
        return {
            "status": "ok" if links else "empty",
            "sizes": sizes,
            "stitches": links,
            "unpaired": len(flags) - len(ends),
        }


def run(fit, out, pilot):
    meta = read(fit / "protocol.json")
    if meta["pilot"] != pilot or any(
        meta["files"][k] != digest(fit / k) for k in ("prob.npy", "inventory.npy")
    ):
        raise ValueError("Bad inputs")
    d = Decoder(meta["vocabulary"])
    probs = np.load(fit / "prob.npy", allow_pickle=False)
    training = csr_matrix(
        np.load(fit / "inventory.npy", allow_pickle=False), dtype=float
    )
    if (
        probs.shape != (32 if pilot else 500, len(d.v))
        or training.shape != (128 if pilot else 10000, len(d.v))
        or (training @ d.matrix.T).nnz
    ):
        raise ValueError("Inconsistent inventory")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, p in enumerate(probs, 1):
        s = d.scores(p)
        j = int(np.argmax(training @ s))
        indices = training.getrow(j).indices.tolist()
        proposals = [indices, d.sequential(s), d.joint(s)]
        if proposals[-1] is not None and sum(s[proposals[-1]]) + 1e-5 < sum(s[indices]):
            raise ValueError("Feasible retrieved plan beats joint optimum")
        rows.append(
            {
                "rank": i,
                **{m: d.graph(v, m) for m, v in zip(MODES, proposals, strict=True)},
            }
        )
        if i % 25 == 0:
            print(i, flush=True)
    record_json(out / "graphs.json", rows)
    record_json(
        out / "protocol.json",
        {
            "pilot": pilot,
            "fit": digest(fit / "protocol.json"),
            "code": digest(Path(__file__)),
            "graphs": digest(out / "graphs.json"),
        },
    )
    print("complete", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("fit", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
