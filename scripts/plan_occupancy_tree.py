"""Decode the fixed Typed head with panel and contact occupancy interactions."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import encode, records, target_of
from compare_vertex_transfer import inputs
from draw_forest_programs import batch
from draw_port_stream import checked
from grade_connected_donors import SEALED, config
from local_choices import FROZEN
from plan_conditional_links import private
from plan_typed_links import attach
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import block_diag, coo_matrix, vstack
from seam_fragments import signature
from train_typed_links import Slots, backbone, pool, protocol

PLAN = Path("docs/occupancy-tree.md")
ARMS = ("base", "local", "shift", "global", "unary")


def forest(x, keys):
    if x.ndim != 2 or x.shape[1] != len(keys) or not np.isin(x, [0, 1]).all():
        raise ValueError("Binary table")
    seen = set()
    nodes = []
    for i, k in enumerate(keys):
        if len(k) == 2 and k[0] == k[1]:
            continue
        col = x[:, i]
        if col.min() == col.max():
            continue
        code = np.packbits(col != col[0]).tobytes()
        if code not in seen:
            nodes.append(i)
            seen.add(code)
    a = x[:, nodes].astype(float)
    n = len(x)
    c = a.sum(0)
    joint = a.T @ a
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    edges = []
    for i, j in zip(*np.triu_indices(len(nodes), 1), strict=True):
        both = joint[i, j]
        if both * n == c[i] * c[j]:
            continue
        p = np.array([[n - c[i] - c[j] + both, c[j] - both], [c[i] - both, both]]) / n
        q = p.sum(1, keepdims=True) * p.sum(0, keepdims=True)
        nz = p > 0
        mi = np.sum(p[nz] * np.log(p[nz] / q[nz]))
        if mi > 0:
            edges.append((-mi, nodes[i], nodes[j]))
    pairs = []
    for _, i, j in sorted(edges):
        u, v = find(i), find(j)
        if u != v:
            parent[u] = v
            pairs.append((i, j))
    return np.array(nodes, dtype=int), np.array(pairs, dtype=int).reshape(-1, 2)


def evidence(x, pairs):
    a, b = x[:, pairs[:, 0]], x[:, pairs[:, 1]]
    ab = (a * b).sum(0, dtype=float)
    u, v = a.sum(0, dtype=float), b.sum(0, dtype=float)
    p = (
        np.stack([len(x) - u - v + ab, v - ab, u - ab, ab], axis=1).reshape(-1, 2, 2)
        + 0.5
    ) / (len(x) + 2)
    return np.log(p / (p.sum(1, keepdims=True) * p.sum(2, keepdims=True)))


class Cover:
    def __init__(self, dec, pairs):
        self.dec = dec
        self.pairs = pairs
        m = len(dec.groups)
        k = len(pairs)
        self.integer = np.r_[np.ones(m), np.zeros(k)]
        i, j = dec.offsets[pairs].T
        h = m + np.arange(k)
        # y <= skip_i, y <= skip_j, skip_i + skip_j - y <= 1
        r = np.arange(k)
        row = np.concatenate([r, r, r + k, r + k, r + 2 * k, r + 2 * k, r + 2 * k])
        col = np.concatenate([h, i, h, j, i, j, h])
        data = np.repeat([1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0], k)
        extra = coo_matrix((data, (row, col)), shape=(3 * k, m + k))
        mat = vstack([block_diag([dec.A, coo_matrix((0, k))]), extra], format="csc")
        self.cons = LinearConstraint(
            mat,
            np.r_[dec.lo, np.full(3 * k, -np.inf)],
            np.r_[dec.hi, np.zeros(2 * k), np.ones(k)],
        )

    def solve(self, z, w, unary, base):
        d = self.dec
        a, b, c, e = w.reshape(len(w), 4).T
        i, j = d.offsets[self.pairs].T
        fine, broad = d.costs(z)
        cost = np.r_[fine, -(a - b - c + e)]
        np.add.at(cost, i, e - b)
        np.add.at(cost, j, e - c)
        cost[d.offsets[:-1]] += unary
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*threads.*"
            )
            sol = milp(
                cost,
                integrality=self.integer,
                bounds=Bounds(0, 1),
                constraints=self.cons,
                options={"threads": 1, "node_limit": 2000, "mip_rel_gap": 0.0},
            )
        if not sol.success:
            return {"failure": int(sol.status)}
        ids = np.flatnonzero(sol.x[: len(z)] > 0.5)
        v = d.unpack(ids, fine, broad)

        def loss(picks):
            present = (np.asarray(picks) > 0).astype(int)
            u, t = present[self.pairs].T
            return (
                fine[d.offsets[:-1] + picks].sum()
                - w[np.arange(len(w)), u, t].sum()
                - unary @ present
            )

        value = loss(v["picks"])
        gain = loss(base) - value
        if abs(value - (sol.fun - e.sum() - unary.sum())) > 1e-5 or gain < -1e-5:
            raise ValueError("Wrong objective")
        return {**v, "gain": float(gain)}


def training(paired, dec):
    rows = np.zeros((10000, len(dec.keys)), dtype=np.int8)
    pos = {k: i for i, k in enumerate(dec.keys)}
    ids = set()
    for i, r in enumerate(records(paired / "program.train.jsonl")):
        if r["split"] != "train" or r["design_id"] in ids:
            raise ValueError("Training order")
        ids.add(r["design_id"])
        for k, v in encode(json.loads(target_of(r))).items():
            g = pos[k]
            if v not in dec.vocab[g]:
                raise ValueError("Unknown option")
            rows[i, g] = 1
    if len(ids) != len(rows):
        raise ValueError("Training size")
    return rows


@torch.no_grad()
def run(features, data, serial, plain, paired, root, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    source = root / "typed_draw"
    donors = root / "connected_donors"
    meta, idx = inputs(source, "all", "plan_typed_links")
    donor, di = inputs(donors, "all", "generate_connected_donors")
    fit = root / "typed_fit"
    src = fit / "all"
    m = read(src / "done.json")
    file = src / "typed.pt"
    if not (
        len(x) == 500
        and digest(source / "all/done.json") == FROZEN[0]
        and digest(donors / "all/done.json") == SEALED
        and donor["training"] == config(paired)
        and donor["training"]["paired"] == cfg["paired"] == meta["paired"]
        and meta["fit"] == digest(src / "done.json")
        and protocol(data, plain, cfg) == read(fit / "protocol.json")
        and m["orders"] == cfg["orders"]
        and m["source"] == digest(fit / "protocol.json")
        and digest(file) == m["fits"]["typed"]["hash"]
    ):
        raise ValueError("Incompatible archives")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, m["vocab"], strict=True)
    ]
    dec = Search(keys, vocab)
    model = Slots(x.size(1), [range(j) for j in m["width"]])
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    model.eval()
    raw = torch.cat([model.net(x[:112]), model.net(x[112:])])
    scores = pool(raw, torch.tensor(m["parent"]), len(m["bank"])).numpy()
    raw = raw.numpy()
    table = training(paired, dec)
    nodes, pairs = forest(table, keys)
    cover = Cover(dec, pairs)
    global_w = evidence(table, pairs)
    print(
        "Representatives, panels, tree edges",
        len(nodes),
        int(dec.panels[nodes].sum()),
        len(pairs),
        flush=True,
    )
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "helpers": {
            **meta["helpers"],
            **donor["helpers"],
            **signature(
                (
                    "plan_typed_links",
                    "local_choices",
                    "grade_connected_donors",
                    "boundary_bundles",
                    "propose_bundle_graphs",
                    "decode_boundary_bundles",
                    "draw_forest_programs",
                    "compare_vertex_transfer",
                    "draw_port_stream",
                    "train_typed_links",
                    "fit_stitch_address_table",
                )
            ),
        },
        "base": FROZEN[0],
        "donors": SEALED,
        "paired": cfg["paired"],
        "nodes": nodes.tolist(),
        "pairs": pairs.tolist(),
    }

    def near(i):
        rows = checked(donors, di, i)["neighbors"]
        if (
            len(rows) != 64
            or len(set(rows)) != 64
            or min(rows) < 0
            or max(rows) >= len(table)
        ):
            raise ValueError("Neighbors")
        return table[rows]

    def one(i):
        j = (i - 1 + 250) % 500 + 1
        z = scores[i - 1]
        base = checked(source, idx, i)["plans"]["typed"]

        def emit(v):
            return attach(dec, v, m["bank"], raw[i - 1])

        check = emit(dec.unpack(dec.offsets[:-1] + base["picks"], *dec.costs(z)))
        if (
            any(
                check[k] != base[k]
                for k in ("actions", "operations", "mode", "stitches", "slots")
            )
            or abs(check["fine"] - base["regret"]) > 1e-5
        ):
            raise ValueError("Wrong baseline")
        local = near(i)
        zero = np.zeros(len(keys))
        unary = zero.copy()
        count = local[:, nodes].sum(0)
        unary[nodes] = np.log((1 + count) / (1 + len(local) - count))
        plans = {"base": base}
        for arm, w in (
            ("local", evidence(local, pairs)),
            ("shift", evidence(near(j), pairs)),
            ("global", global_w),
            ("unary", np.zeros_like(global_w)),
        ):
            plans[arm] = emit(
                cover.solve(z, w, unary if arm == "unary" else zero, base["picks"])
            )
        return {
            "plans": plans,
            "baseline": idx[f"case_{i:03d}.json"],
            "banks": [di[f"case_{t:03d}.json"] for t in (i, j)],
        }

    batch(root / "occupancy_tree", stamp, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
