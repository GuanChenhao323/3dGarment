"""Joint prefix and matching optimization with nested feasible sets."""

import warnings
from collections import defaultdict

import numpy as np
from anonymous_pattern import LIMIT, plan
from read_bundle_roles import emit
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from experiments.structure.atomic_edges import compile_row


def attach(c, selected, tokens, ids, logits, use_mode):
    names, stitches, _ = plan(tokens)
    slots = sorted(k[0] for k in selected if len(k) == 1)
    lut = dict(zip(names, slots, strict=True))
    offsets = np.cumsum([0] + [len(v) for _, v in c.bank])
    opts = {}
    for h in ids:
        (p, q, i, j, f), v = c.bank[h]
        a, b = (p, i), (q, j)
        if f >= 2:
            a, b = b, a
        r = int(np.argmax(logits[offsets[h] : offsets[h + 1]]))
        m = int(np.argmax([n for _, _, n in v]))

        def operation(index, v=v):
            t, x, _ = v[index]
            return emit((t - 2 if t > 4 else t, x), 0)

        opts[a, b, f % 2] = (operation(m if use_mode else r), operation(m))
    values = []
    for (p, i), (q, j), f in stitches:
        values.append(opts.pop(((lut[p], i), (lut[q], j), f)))
    if opts:
        raise ValueError("Missing operations")
    return {
        "actions": tokens,
        "stitches": stitches,
        "slots": slots,
        "operations": [a for a, _ in values],
        "mode": [b for _, b in values],
    }


def sparse(entries, shape):
    i, j, value = zip(*entries, strict=True)
    return coo_matrix((np.array(value, dtype=float), (i, j)), shape=shape).tocsc()


class Program:
    def __init__(self, c, vocab, mode):
        self.c = c
        self.vocab = vocab
        self.mode = mode
        if mode not in ("free", "masks", "bundles"):
            raise ValueError("Unknown domain")
        selections = []
        blocks = []
        rhs = []
        mat = []

        def row(terms, lo, hi):
            mat.extend((len(rhs), k, v) for k, v in terms if v)
            rhs.append((lo, hi))

        costs = []
        contacts = defaultdict(list)
        for p, lo, hi in c.slots:
            if mode == "free":
                for i in range(lo, hi):
                    k = len(selections)
                    selections.append((i,))
                    costs.append((k, i, 1))
                    contacts[i].append((k, -1))
                    if i > lo:
                        row([(k, 1), (k - 1, -1)], 0 if i < lo + 3 else -np.inf, 0)
            else:
                begin = len(selections)
                for mask in vocab[p,]:
                    if not mask:
                        continue
                    k = len(selections)
                    selections.append(tuple(range(lo, lo + len(mask))))
                    for i, v in enumerate(mask, lo):
                        costs.append((k, i, 1))
                        if v:
                            contacts[i].append((k, -1))
                row([(k, 1) for k in range(begin, len(selections))], 0, 1)
        n = len(selections)
        if mode == "bundles":
            index = {v: i for i, v in enumerate(c.atoms)}
            for key, opts in vocab.items():
                if len(key) != 2:
                    continue
                begin = len(blocks)
                for group in opts:
                    if group:
                        blocks.append(tuple(index[(*key, *item)] for item in group))
                row([(n + k, 1) for k in range(begin, len(blocks))], 0, 1)
        else:
            blocks = [(j,) for j in range(len(c.atoms))]
        for k, block in enumerate(blocks, n):
            for j in block:
                costs.append((k, c.width + j, 1))
                for i in c.ends[j]:
                    contacts[i].append((k, 1))
        for terms in contacts.values():
            row(terms, -np.inf if mode == "free" else 0, 0)
        starts = {i for _, i, _ in c.slots}
        row(
            [(j, len(v) + int(v[0] in starts)) for j, v in enumerate(selections)],
            0,
            LIMIT,
        )
        row([(j, len(v)) for j, v in enumerate(blocks, n)], 1, np.inf)
        dim = n + len(blocks)
        self.obj = sparse(costs, (dim, c.width + len(c.atoms)))
        self.A = sparse(mat, (len(rhs), dim))
        self.lo, self.hi = np.asarray(rhs, float).T
        self.selections = selections
        self.blocks = blocks

    def solve(self, x, link):
        x, link = np.asarray(x, float), np.asarray(link, float)
        c = self.c
        g = x[:, 1] - x[:, 0]
        w = link + (x[:, 2] - x[:, 1])[c.ends].sum(1)
        scores = self.obj @ np.r_[g, w]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*threads.*"
            )
            sol = milp(
                -scores,
                integrality=1,
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(self.A, self.lo, self.hi),
                options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
            )
        if not sol.success:
            if sol.status not in (1, 2):
                raise ValueError(sol.message)
            return {"failure": "node_limit" if sol.status == 1 else "infeasible"}
        chosen = np.rint(sol.x)
        n = len(self.selections)
        state = np.zeros(c.width, int)
        for j in np.flatnonzero(chosen[:n]):
            state[list(self.selections[j])] = 1
        ids = sorted(i for j in np.flatnonzero(chosen[n:]) for i in self.blocks[j])
        endpoints = c.ends[ids].ravel()
        if (
            not ids
            or len(set(endpoints)) != len(endpoints)
            or not state[endpoints].all()
        ):
            raise ValueError("Invalid sewing assignment")
        state[endpoints] = 2
        objective = (x[np.arange(c.width), state] - x[:, 0]).sum() + link[ids].sum()
        values = self.A @ chosen
        if (
            abs(objective + sol.fun) > 1e-5
            or np.any(values < self.lo)
            or np.any(values > self.hi)
        ):
            raise ValueError("Wrong objective")
        try:
            choice, tokens = compile_row(c.slots, state, [c.atoms[i] for i in ids])
        except ValueError as e:
            if str(e) != "Too many open seams":
                raise
            return {"failure": "live_limit"}
        new_mask = sum(
            len(k) == 1 and v not in self.vocab[k] for k, v in choice.items()
        )
        new_bundle = sum(
            len(k) == 2 and v not in self.vocab[k] for k, v in choice.items()
        )
        if (self.mode != "free" and new_mask) or (
            self.mode == "bundles" and new_bundle
        ):
            raise ValueError("Escaped domain")
        return {
            "choice": choice,
            "actions": tokens,
            "ids": ids,
            "score": float(objective),
            "new_mask": new_mask,
            "new_bundle": new_bundle,
        }
