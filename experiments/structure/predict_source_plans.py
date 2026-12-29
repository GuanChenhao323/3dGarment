"""Generate a complete layout using positive typed choices from a short list of training rows."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
from audit_bundle_counts import vocabulary
from predict_stitch_program import digest, read
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from train_panel_rebalance import ORIGINAL

from experiments.structure import draw_supervision as store
from experiments.structure import local_parent_programs as model
from experiments.structure import predict_height_routing as base
from experiments.structure import train_height_controls as ctrl

dec = base.dec
STUDY = "source_plans"
SPEC = Path("docs/source-selection.md")
ARMS = ("greedy", "prefix", "top", "shift")
HEIGHT = "e4a19b6a382c77c54efde20bc9661718a384cc99b84e62bc4d29fe5a11145fab"


def rank(matrix, w):
    live = w.copy()
    picks = []
    for j in range(4):
        z = matrix @ live
        if not j:
            top = np.argsort(-z, kind="stable")[:4].tolist()
        z[picks] = -np.inf
        t = int(z.argmax())
        picks.append(t)
        live[matrix[t].indices] = 0.0
    return picks, top


def choose(matrix, scores, width):
    group = np.repeat(np.arange(len(width)), width)
    offsets = np.cumsum([0, *width])[:-1]
    weight = np.exp(scores - np.maximum.reduceat(scores, offsets)[group])
    weight /= np.add.reduceat(weight, offsets)[group]
    return rank(matrix, weight)


def constrained(decoder, z, active):
    # Keep only legal columns in the integer program. All absent choices are available.
    idx = np.flatnonzero(active)
    top = np.maximum.reduceat(z, decoder.offsets[:-1])
    cost = top[decoder.groups] - z
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        sol = milp(
            cost[idx],
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(decoder.A[:, idx], decoder.lo, decoder.hi),
            options={"threads": 1, "node_limit": 2000, "mip_rel_gap": 0.0},
        )
    if not sol.success:
        return {"failure": str(sol.status)}
    picks = idx[sol.x > 0.5]
    b = decoder.A[:, picks].sum(axis=1).A1
    if (
        np.any(b < decoder.lo)
        or np.any(b > decoder.hi)
        or abs(cost[picks].sum() - sol.fun) > 1e-5
    ):
        raise ValueError("Inconsistent solution")
    selected = {
        k: v[j]
        for k, v, j in zip(
            decoder.keys, decoder.vocab, picks - decoder.offsets[:-1], strict=True
        )
    }
    try:
        actions = model.compile_actions(selected)
    except ValueError as e:
        return {"failure": str(e)}
    return {
        "picks": (picks - decoder.offsets[:-1]).tolist(),
        "actions": actions,
        "regret": float(sol.fun),
        "mismatch": 0,
    }


class Context:
    def __init__(self, lib, meta):
        self.bank = meta["bank"]
        self.width = meta["width"]
        keys, vocab = vocabulary(meta)
        self.decoder = dec.Decoder(keys, vocab)
        self.search = dec.Search(keys, vocab)
        self.starts = np.cumsum([0] + [max(1, len(v)) for v in self.bank])
        self.skip = self.starts[self.decoder.offsets[:-1]]
        self.logs = {}
        rows, groups, _, _ = lib
        values = []
        columns = []
        for g, (k, options) in enumerate(zip(keys, vocab, strict=True)):
            for j, v in enumerate(options[1:], 1):
                col = self.decoder.offsets[g] + j
                for opt, m, s, _ in groups[k, model.norm(k, v)]:
                    if opt != v:
                        continue
                    if s is None:
                        h = 0
                        available = list(model.pc.ids(m))
                    else:
                        h = next(
                            i for i, r in enumerate(self.bank[col]) if r[0] == s.types
                        )
                        available = s.ids
                        if s.logs[0].tolist() != self.bank[col][h][1]:
                            raise ValueError("Changed medians")
                    fine = int(self.starts[col] + h)
                    if s is not None:
                        self.logs[fine] = {
                            i: vals.tolist()
                            for i, vals in zip(available, s.logs[1:], strict=True)
                        }
                    values.extend(available)
                    columns.extend([fine] * len(available))
        self.matrix = csr_matrix(
            (np.ones(len(values)), (values, columns)),
            shape=(len(rows), sum(self.width)),
        )
        if (
            not np.all(self.matrix.data == 1)
            or not np.array_equal(self.matrix.sum(1).A1, list(map(len, rows)))
            or self.matrix[:, self.skip].nnz
        ):
            raise ValueError("Different source incidence")

    def plan(self, raw, ids):
        donor = {}
        for i in ids:
            for j in self.matrix[i].indices:
                donor.setdefault(int(j), i)
        avail = np.zeros(len(raw), dtype=bool)
        avail[list(donor)] = True
        avail[self.skip] = True
        if not np.isfinite(raw).all() or np.min(raw) <= -1e5:
            raise ValueError("Invalid network outputs")
        masked = np.where(avail, raw, -1e6)
        merged = np.logaddexp.reduceat(masked, self.starts[:-1])
        active = np.logical_or.reduceat(avail, self.starts[:-1])
        p = constrained(self.decoder, merged, active)
        plan = dec.attach(self.decoder, p, self.bank, masked)
        dec.check(self.search, self.bank, plan, masked, merged)
        if "actions" not in plan:
            return plan
        bank = self.bank.copy()
        suppliers = []
        for g, j in enumerate(plan["picks"]):
            if not j:
                continue
            col = int(self.decoder.offsets[g] + j)
            lo, hi = self.starts[col : col + 2]
            h = int(np.argmax(masked[lo:hi]))
            t = int(lo + h)
            i = donor[t]
            suppliers.append([g, t, i + 1])
            if self.bank[col]:
                op, _, n = bank[col][h]
                bank[col] = bank[col].copy()
                bank[col][h] = [op, self.logs[t][i], n]
        copy = dec.attach(self.decoder, p, bank, masked)
        if copy["stitches"] != plan["stitches"] or any(
            (a == 0) != (b == 0) or (a and a[:2] != b[:2])
            for a, b in zip(plan["operations"], copy["operations"], strict=True)
        ):
            raise ValueError("Different roles")
        # 'mode' is a global lookup in the shared helper. Do not expose it as a selected operation.
        del plan["mode"]
        return {**plan, "copy": copy["operations"], "suppliers": suppliers}


def generate(i, ctx, raw):
    sel, top = choose(ctx.matrix, raw[i - 1], ctx.width)
    other = choose(ctx.matrix, raw[(i - 1 + 250) % 500], ctx.width)[0]
    choices = {"greedy": sel, "prefix": sel[:2], "top": top, "shift": other}
    return {
        "choices": {k: [v + 1 for v in ids] for k, ids in choices.items()},
        "plans": {k: ctx.plan(raw[i - 1], ids) for k, ids in choices.items()},
    }


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, scores, h = base.load_bank(
        root, features, data, serial, plain, tower, cells, ctrl.PARENT
    )
    meta = root / "typed_fit/all/done.json"
    if (
        digest(meta) != ORIGINAL
        or h != digest(paired / "paired.json")
        or any(m[k] != read(meta)[k] for k in ("keys", "vocab", "bank", "width"))
    ):
        raise ValueError("Unrecognized source bank")
    bands = read(root / "height_fit/all/done.json")["bands"]
    ctx = Context(model.training(data, paired, m, h, bands), m)
    raw = scores["height"][0].astype(float)
    tag = {
        "archives": {base.STUDY: HEIGHT},
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": ctrl.PARENT,
        "paired": h,
        "bank": ORIGINAL,
        "modules": [digest(Path(t.__file__)) for t in (model, base, dec, store)],
        "helpers": dec.signature(
            (
                "plan_typed_links",
                "decode_boundary_bundles",
                "train_typed_links",
                "read_bundle_roles",
                "boundary_bundles",
                "propose_bundle_graphs",
            )
        ),
    }
    store.stage(
        root, STUDY, tag, full, published, lambda i, items, sig: generate(i, ctx, raw)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in base.fit.ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
