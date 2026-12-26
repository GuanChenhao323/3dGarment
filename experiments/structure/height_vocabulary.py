"""Optimistic program coverage under arbitrary target-edge permutations."""

import argparse
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import LIMIT, MAX_LIVE
from audit_ordered_instructions import quality
from audit_realized_graphs import named
from boundary_bundles import compile_actions
from compare_visible_repairs import pair
from ordered_dictionary import mark
from plan_typed_links import attach
from predict_stitch_program import digest, read, record_json
from program_relabeling import groups, minimum
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_matrix
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature

from experiments.structure import grade_height_controls as control
from experiments.structure import predict_height_routing as src

POLICIES = ("image", "mode", "any", "image_roles", "any_roles")
CAP = 2000


def matches(proposed, targets, loop, level):
    """Parallel stitches may permute. A loop may interchange its two ends."""
    if len(proposed) != len(targets) or not proposed:
        return False

    def fits(p, q):
        if loop and p[0] != "seam_equal":
            p = (p[0], q[1], p[2], None)
        return quality(p, q) >= level

    if len(targets) == 1:
        return fits(proposed[0], targets[0])
    c = np.array([[int(not fits(p, q)) for q in targets] for p in proposed])
    return not c[linear_sum_assignment(c)].any()


class Bank:
    def __init__(self, dec, bank):
        self.dec = dec
        self.bank = bank
        self.starts = np.cumsum([0] + [max(1, len(r)) for r in bank])
        self.masks = defaultdict(list)
        self.links = defaultdict(list)
        for g, (key, opts) in enumerate(zip(dec.keys, dec.vocab, strict=True)):
            if opts[0]:
                raise ValueError("Missing absence")
            for j, v in enumerate(opts[1:], 1):
                col = int(dec.offsets[g]) + j
                if len(key) == 1:
                    if len(v) < 3:
                        raise ValueError("Short mask")
                    ports = frozenset(i for i, b in enumerate(v) if b)
                    self.masks[len(ports)].append((key[0], ports, col, len(v) + 1))
                    continue
                a, b = key
                left = frozenset(i for i, _, _ in v)
                right = frozenset(i for _, i, _ in v)
                if (
                    not bank[col]
                    or len(left) != len(v)
                    or len(right) != len(v)
                    or (a == b and left & right)
                ):
                    raise ValueError("Bad template")
                mode = int(np.argmax([r[2] for r in bank[col]]))
                for h, (types, logs, _) in enumerate(bank[col]):
                    for swap in range(1 if a == b else 2):
                        marks = tuple(
                            mark(c, r, (f // 2) ^ swap)
                            for (_, _, f), c, r in zip(v, types, logs, strict=True)
                        )
                        slot = (b, a, right, left) if swap else (a, b, left, right)
                        if a == b:
                            slot = (a, a, left | right, frozenset())
                        self.links[a == b, len(v)].append((*slot, col, h, mode, marks))

    def choices(self, z):
        if len(z) != self.starts[-1] or not np.isfinite(z).all():
            raise ValueError("Invalid scores")
        return [
            int(np.argmax(z[a:b]))
            for a, b in zip(self.starts[:-1], self.starts[1:], strict=True)
        ]

    def domains(self, truth, picks, policy):
        required = defaultdict(list)
        degree = Counter()
        for (a, b), (k, donor, value, receiver) in sorted(truth.items()):
            u, v = a[0], b[0]
            degree.update((u, v))
            required[u, v].append((k, a == donor, value, receiver))
        if not required or len(truth) > MAX_LIVE:
            raise ValueError("Need live-pointer check")
        masks = {u: self.masks[n] for u, n in degree.items()}
        links = {}
        for (u, v), targets in required.items():
            links[u, v] = options = []
            used = set()
            for a, b, pa, pb, col, h, mode, marks in self.links[u == v, len(targets)]:
                if policy.startswith("image") and picks[col] != h:
                    continue
                if policy == "mode" and h != mode:
                    continue
                key = (a, b, pa, pb)
                if key in used or len(pa) > degree[u] or len(pb) > degree[v]:
                    continue
                if matches(
                    marks, targets, u == v, 3 if policy.endswith("roles") else 4
                ):
                    used.add(key)
                    options.append((*key, col, h))
            if not options:
                break
        return masks, links

    def compile(self, truth, z, policy, panels, joins):
        dec = self.dec
        indices = [0] * len(dec.keys)
        logits = np.zeros_like(z)
        selected = {}
        mapping = {}
        for col, h in [
            *((r[2], 0) for r in panels.values()),
            *((r[4], r[5]) for r in joins.values()),
        ]:
            g = int(dec.groups[col])
            k = dec.keys[g]
            if k in selected:
                raise ValueError("Aliased slots")
            indices[g] = int(col - dec.offsets[g])
            selected[k] = dec.vocab[g][indices[g]]
            logits[self.starts[col] + h] = 1
        for u, (a, *_) in panels.items():
            mapping[a] = u
        actions = compile_actions(selected)
        plan = {"actions": actions, "picks": indices}
        v = attach(dec, plan, self.bank, logits)
        frozen = attach(dec, plan, self.bank, z)
        if policy.startswith("image") and v["operations"] != frozen["operations"]:
            raise ValueError("Reader drift")
        if policy == "mode" and v["operations"] != frozen["mode"]:
            raise ValueError("Lookup drift")
        sizes, edges = named(v)
        if set(mapping) != set(sizes):
            raise ValueError("Different panel set")
        ops = {}
        for (a, b, _), cmd in zip(edges, v["operations"], strict=True):
            if not cmd:
                op = ["seam_equal", a, b]
            else:
                kind, side, num = cmd
                op = [kind, (a, b)[side], (a, b)[1 - side], num]
            ops[pair(a, b)] = op
        dst = groups(truth, {k: k for k in mapping.values()})
        src = groups(ops, mapping)
        level = "side" if policy.endswith("roles") else "three"
        if (
            len(ops) != len(truth)
            or src.keys() != dst.keys()
            or minimum(ops, truth, src, dst, mapping, level)
        ):
            raise ValueError("Cannot reproduce the complete command assignment")
        return {
            "plan": v,
            "mapping": mapping,
            "columns": [[r[4], r[5]] for r in joins.values()],
        }


def reduce_options(masks, links):
    while True:
        if any(not r for r in (*masks.values(), *links.values())):
            return False
        changed = False
        supported = defaultdict(list)
        for u, domain in masks.items():
            for a, pa, _, _ in domain:
                supported[u, a].append(pa)
        allowed = {u: {a for a, *_ in domain} for u, domain in masks.items()}
        for (u, v), opts in links.items():
            ok = [
                row
                for row in opts
                if any(row[2] <= m for m in supported[u, row[0]])
                and any(row[3] <= m for m in supported[v, row[1]])
            ]
            links[u, v] = ok
            changed |= len(ok) != len(opts)
            allowed[u] &= {r[0] for r in ok}
            allowed[v] &= {r[1] for r in ok}
        for u, domain in masks.items():
            masks[u] = [m for m in domain if m[0] in allowed[u]]
            changed |= len(masks[u]) != len(domain)
        if not changed:
            return True


def solve(masks, links, limit=LIMIT):
    """One mask per participant and one bundle per contact, conserving all ports."""
    if not reduce_options(masks, links):
        return 0, {}, {}
    columns = []
    rows = []
    bounds = []
    slot = defaultdict(list)
    port = defaultdict(list)
    size = []

    def add(terms, lo=0, hi=0):
        rows.extend((len(bounds), j, w) for j, w in terms)
        bounds.append((lo, hi))

    for u, domain in masks.items():
        ids = []
        for r in domain:
            a, ports, _, cost = r
            j = len(columns)
            columns.append((0, u, r))
            ids.append((j, 1))
            size.append((j, cost))
            slot[a].append((j, 1))
            for i in sorted(ports):
                port[u, a, i].append((j, 1))
        add(ids, 1, 1)
    for (u, v), opts in links.items():
        ids = []
        for r in opts:
            a, b, left, right, _, _ = r
            j = len(columns)
            columns.append((1, (u, v), r))
            ids.append((j, 1))
            for i in sorted(left):
                port[u, a, i].append((j, -1))
            for i in sorted(right):
                port[v, b, i].append((j, -1))
        add(ids, 1, 1)
    for terms in slot.values():
        add(terms, 0, 1)
    for terms in port.values():
        add(terms)
    add(size, 0, limit)
    i, j, w = zip(*rows, strict=True)
    c = coo_matrix((w, (i, j)), shape=(len(bounds), len(columns))).tocsc()
    lo, hi = np.array(bounds).T
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        result = milp(
            np.zeros(len(columns)),
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(c, lo, hi),
            options={"threads": 1, "node_limit": CAP},
        )
    if result.status == 2:
        return 0, {}, {}
    if result.x is None:
        return -1, {}, {}
    x = np.rint(result.x).astype(int)
    if np.any((x < 0) | (x > 1)) or np.any(c @ x < lo) or np.any(c @ x > hi):
        raise ValueError("Invalid integral witness")
    chosen = ({}, {})
    for pos in np.flatnonzero(x):
        kind, k, v = columns[pos]
        chosen[kind][k] = v
    return 1, *chosen


STUDY = "height_vocabulary"
SPEC = Path("docs/height-vocabulary-limit.md")
TRAINED = "5604f9cbde30b0f753a97a2a50ed18768871e71b2d7734ab20cb7b2053849872"
ARCHIVES = {
    "height_draw": "e4a19b6a382c77c54efde20bc9661718a384cc99b84e62bc4d29fe5a11145fab",
    "supervision_grade": "cfef3f9ae65dd3b602b6fee517e3cf5d144bfe69f475a27f4f7e3980690c4fde",
}


def evaluate(lib, z, source, history, ref, sig):
    p = source["plans"]["height"]
    top = history["outputs"]["height"]
    truth = expected(*reference(ref))
    target = src.old.structure(json.loads(ref["geometry_text"]))
    if (
        history["input"][1] != sig["height_draw"]
        or top != control.baseline.grade(p, target, truth)
        or attach(lib.dec, p, lib.bank, z) != p
    ):
        raise ValueError("Changed image prediction")
    row = {
        **{k: history[k] for k in ("novel", "unseen", "group")},
        "input": sig,
        "panels": len(p.get("slots", [])) - len(target[0]),
        "stitches": top["pred"] - top["target"],
        "failed": int("actions" not in p),
    }
    if history["novel"]:
        picks = lib.choices(z)
        states = {}
        witnesses = {}
        for policy in POLICIES:
            state, panels, joins = solve(*lib.domains(truth, picks, policy))
            states[policy] = state
            if state == 1:
                witnesses[policy] = lib.compile(truth, z, policy, panels, joins)
        for a, b in (
            ("image", "any"),
            ("mode", "any"),
            ("image", "image_roles"),
            ("image_roles", "any_roles"),
            ("any", "any_roles"),
        ):
            if states[a] == 1 and states[b] == 0:
                raise ValueError("Inconsistent relaxation")
        row.update(states=states, witnesses=witnesses)
    return row


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    root,
    tower,
    cells,
    paired,
    refs,
    full=False,
    published=False,
):
    src.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, scores, sha = src.load_bank(
        root, features, data, serial, plain, tower, cells, TRAINED
    )
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    lib = Bank(src.dec.Decoder(keys, vocab), m["bank"])
    cohort = src.old.cohort(paired, refs)
    arc = {k: src.old.bind(root / k, h) for k, h in ARCHIVES.items()}
    a, b = [read(root / k / "protocol.json") for k in ARCHIVES]
    if (
        a["paired"] != sha
        or b["paired"] != sha
        or sha != digest(paired / "paired.json")
        or b["refs"] != digest(refs)
        or a["fit"] != TRAINED
        or a["code"] != digest(Path(src.__file__))
        or b["code"] != digest(Path(control.__file__))
        or b["archives"]["height_draw"] != ARCHIVES["height_draw"]
    ):
        raise ValueError("Changed sources")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": sha,
        "refs": b["refs"],
        "archives": ARCHIVES,
        "model": TRAINED,
        "node_cap": CAP,
        "modules": [
            digest(Path(k.__file__))
            for k in (src.fit, src.dec, src.archive, src.old, control.baseline)
        ],
        "helpers": signature(
            (
                "program_relabeling",
                "ordered_dictionary",
                "audit_realized_graphs",
                "audit_ordered_instructions",
                "read_bundle_roles",
                "plan_typed_links",
                "anonymous_pattern",
                "boundary_bundles",
                "score_rule_recovery",
                "score_stitch_program",
                "decode_boundary_bundles",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", tag)
    if read(out / "protocol.json") != tag:
        raise ValueError("Protocol drift")
    if full:
        src.old.base.check(out, "first")
    rows = []
    seen = 0
    for i, ref in enumerate(cohort, 1):
        items = [src.old.checked(root / k, v, i) for k, v in arc.items()]
        sig = {k: v[f"case_{i:03d}.json"] for k, v in arc.items()}
        row = evaluate(lib, scores["height"][0][i - 1], *items, ref, sig)
        rows.append({"rank": i, **row})
        if row["novel"]:
            seen += 1
            print("processed", seen, flush=True)
            if seen == 4:
                src.archive.save(out, "first", rows, published or full)
                if not full:
                    return
    if seen != 42 or len(rows) != 500:
        raise ValueError("Changed cohort")
    src.archive.save(out, "all", rows, published, tables(rows))


def sign(x):
    return "under" if x < 0 else "over" if x > 0 else "same"


def tables(rows):
    cross = []
    coverage = []
    for key, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sample = [r for r in rows if key == "all" or r[key]]
        if len(sample) != n:
            raise ValueError("Changed support")
        for a in ("under", "same", "over"):
            for b in ("under", "same", "over"):
                block = [
                    r
                    for r in sample
                    if sign(r["panels"]) == a and sign(r["stitches"]) == b
                ]
                cross.append(
                    {
                        "group": key,
                        "panels": a,
                        "stitches": b,
                        "n": len(block),
                        "failed": sum(r["failed"] for r in block),
                        **{
                            k + "_absolute": sum(abs(r[k]) for r in block)
                            for k in ("panels", "stitches")
                        },
                    }
                )
    sample = [r for r in rows if r["novel"]]
    for bucket, n in (("miss", 34), ("hit", 8), ("total", 42)):
        block = [
            r
            for r in sample
            if bucket == "total" or (bucket == "miss") == bool(r["stitches"])
        ]
        if len(block) != n:
            raise ValueError("Changed count stratum")
        for policy in POLICIES:
            counts = Counter(r["states"][policy] for r in block)
            coverage.append(
                {
                    "stitches": bucket,
                    "policy": policy,
                    "n": n,
                    "feasible": counts[1],
                    "impossible": counts[0],
                    "unresolved": counts[-1],
                    "upper": n - counts[0],
                }
            )
    return {"height_count_cross.csv": cross, "height_vocabulary_limit.csv": coverage}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "root",
        "tower",
        "cells",
        "paired",
        "refs",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
