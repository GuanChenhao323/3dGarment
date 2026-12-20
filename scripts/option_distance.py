"""Minimum new panel and pair choices for one prescribed signed sewing order."""

import warnings
from collections import defaultdict

import numpy as np
from anonymous_pattern import LIMIT, MAX_LIVE
from audit_ordered_instructions import quality, rings
from ordered_dictionary import Join, reduce_domains
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

STAGES = ("structure", "type", "donor", "full")
FAMILIES = ("both", "panels", "pairs")


def variants(lib, join, required, domains, level):
    # Different serializations of one correspondence can have different menu costs.
    left = {join.left[s] for s in domains[join.u]}
    right = {join.right[s] for s in domains[join.v]}
    for slot, source in sorted(left):
        key = (join.u == join.v, slot, tuple(sorted(source)))
        seen = set()
        for col, h, edges in lib.links.get(key, ()):
            if col in seen:
                continue
            values = [edges[slot, i] for i in source]
            other = (values[0][0][0], tuple(w[0][1] for w in values))
            if other not in right or any(
                f != v[1] or quality(v[2], q) < level
                for (_, _, f, q), v in zip(required, values, strict=True)
            ):
                continue
            seen.add(col)
            yield (slot, source), other, col, h


def prepare(lib, target):
    sizes, marks = target
    if len(marks) > 2 * MAX_LIVE or not marks:
        raise ValueError("Need explicit live port constraints")
    domains = {
        u: lib.states(u, n, tuple(i for i in range(n) if (u, i) in marks), "sewn")
        for u, n in sizes.items()
    }
    req = defaultdict(list)
    for (u, i), ((v, j), f, q) in sorted(marks.items()):
        if u <= v:
            req[u, v].append((i, j, f, q))
    joins = []
    for (u, v), edges in sorted(req.items(), key=lambda kv: -len(kv[1])):
        if not all(domains.values()):
            break
        link = Join(lib, u, v, edges, domains)
        link.filter(domains, 1)
        joins.append(link)
    return domains, joins, req


class Model:
    def __init__(self, lib, prepared, level):
        base, joins, req = prepared
        self.lib = lib
        self.level = level
        d = base.copy()
        self.valid = reduce_domains(d, joins, level)
        if not self.valid:
            return
        cols = []
        bounds = []
        matrix = []
        groups = defaultdict(list)

        def add(col):
            j = len(cols)
            cols.append(col)
            groups[lib.dec.groups[col]].append((j, 1))
            return j

        def row(items, lo=0, hi=0):
            matrix.extend((len(bounds), j, w) for j, w in items)
            bounds.append((lo, hi))

        self.x = {}
        self.y = {}
        lengths = []
        for u, states in d.items():
            self.x[u] = {s: add(s.col) for s in states}
            row([(j, 1) for j in self.x[u].values()], 1, 1)
            lengths.extend((j, s.cost) for s, j in self.x[u].items())
        row(lengths, 0, LIMIT)
        for link in joins:
            u, v = link.u, link.v
            left = defaultdict(list)
            right = defaultdict(list)
            for s, j in self.x[u].items():
                left[link.left[s]].append((j, 1))
            for s, j in self.x[v].items():
                right[link.right[s]].append((j, 1))
            for a, b, col, h in variants(lib, link, req[u, v], d, level):
                j = add(col)
                self.y[j] = (col, h)
                left[a].append((j, -1))
                right[b].append((j, -1))
            for z in [*left.values(), *right.values()]:
                row(z)
        for items in groups.values():
            row(items, 0, 1)
        i, j, w = zip(*matrix, strict=True)
        self.cols = np.array(cols)
        self.a = coo_matrix((w, (i, j)), shape=(len(bounds), len(cols))).tocsc()
        self.lo, self.hi = np.array(bounds).T

    def minimize(self, menu, truth, family):
        if not self.valid:
            return None
        dec = self.lib.dec
        if family not in FAMILIES or menu.shape != dec.groups.shape:
            raise ValueError("Invalid menu")
        include = (
            np.ones(len(dec.keys), dtype=bool)
            if family == "both"
            else dec.panels == (family == "panels")
        )
        # Baseline pays for all absences. Selecting a nonempty option replaces its absence.
        absent = dec.offsets[:-1]
        penalties = (~menu & include[dec.groups]).astype(int)
        delta = penalties[self.cols] - penalties[absent[dec.groups[self.cols]]]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*threads.*"
            )
            z = milp(
                delta,
                integrality=1,
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(self.a, self.lo, self.hi),
                options={"threads": 1, "mip_rel_gap": 0.0, "time_limit": 30.0},
            )
        if z.status == 2:
            return None
        if not z.success or abs(z.fun - z.mip_dual_bound) > 1e-6:
            raise RuntimeError(z.message)
        x = np.rint(z.x).astype(int)
        value = self.a @ x
        if (
            not np.allclose(x, z.x, atol=1e-6)
            or np.any(value < self.lo)
            or np.any(value > self.hi)
        ):
            raise ValueError("Fractional or invalid witness")
        chosen = {
            u: s for u, options in self.x.items() for s, j in options.items() if x[j]
        }
        picks = [t for j, t in self.y.items() if x[j]]
        full = absent.copy()
        active = self.cols[x == 1]
        full[dec.groups[active]] = active
        missing = full[~menu[full]]
        distance = int(include[dec.groups[missing]].sum())
        if abs(distance - (z.fun + penalties[absent].sum())) > 1e-6:
            raise ValueError("Absence accounting")
        witness = self.lib.materialize(chosen, picks, truth, "sewn", self.level)
        return {"distance": distance, "missing": missing.tolist(), "witness": witness}


def measure(lib, target, menu):
    truth = rings(target, False), rings(target, True)
    prep = prepare(lib, target)
    result = {}
    for level, k in enumerate(STAGES, 1):
        model = Model(lib, prep, level)
        z = model.minimize(menu, truth, "both")
        if z is None:
            break
        result[k] = z
        if level == 1:
            for family in FAMILIES[1:]:
                result[family] = (
                    model.minimize(menu, truth, family) if z["distance"] else z
                )
    ds = [result[k]["distance"] for k in STAGES if k in result]
    if ds and (
        ds != sorted(ds) or ds[0] < sum(result[k]["distance"] for k in FAMILIES[1:])
    ):
        raise ValueError("Inconsistent distance bounds")
    return result
