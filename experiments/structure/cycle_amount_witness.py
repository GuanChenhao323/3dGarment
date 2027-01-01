"""Check simultaneous support for all failed numerical bundles in a signed plan."""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from audit_ordered_instructions import bottleneck, quality
from audit_seam_menus import maps
from predict_stitch_program import digest, read
from scipy.optimize import linear_sum_assignment
from train_typed_links import label_row

from experiments.structure import grade_role_cycles as prev
from experiments.structure.incident_witness import mark
from experiments.structure.transition_amounts import physical

grade = prev.grade
pred = prev.pred
store = pred.store
STUDY = "cycle_amount_witness"
SPEC = Path("docs/cycle-amount-witness.md")
DRAW = "07e6ade7ee5ea23144fcf7a1d785776bd3a6e9ccf87d23309cff93d475460c25"
GRADE = "b49d9090b53b750abdeb570c2a4210d1268524e93facf287c567a57d4022ddf7"
FIELDS = (
    "signed",
    "directed",
    "full",
    "one",
    "local",
    "shared",
    "relaxed",
    "single_error",
    "multiple_errors",
)
ALL = (1 << 10000) - 1


def relax(code):
    return tuple(x if x < 5 else x - 2 for x in code)


def inventory(data, paired, cfg, m):
    keys, vocab, y, offsets = pred.reg.train_rows(data, paired, cfg, 10000)
    if pred.reg.compact([keys, vocab]) != pred.reg.compact([m["keys"], m["vocab"]]):
        raise ValueError("Different keys")
    where = {k: j for j, k in enumerate(keys)}
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Label drift")
    labels = np.load(data / "program.npy", allow_pickle=False)
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        tokens = z["steps"][:, 0]
    offsets0 = np.cumsum([0] + list(map(len, vocab)))
    by = defaultdict(list)
    for rank, (ids, (a, b)) in enumerate(
        zip(y.numpy(), pairwise(offsets), strict=True)
    ):
        choices = [v[j] for v, j in zip(vocab, ids - offsets0[:-1], strict=True)]
        for key, c, logs in label_row(keys, choices, tokens[a:b], labels[a:b]):
            by[(int(ids[where[key]]), c)].append((rank, tuple(logs)))
    bank = m["bank"]
    starts = np.cumsum([0] + [max(1, len(v)) for v in bank])
    local = {}
    shared = defaultdict(set)
    relaxed = defaultdict(set)
    for i, opts in enumerate(bank):
        for j, (code, median, n) in enumerate(opts):
            c = tuple(code)
            rows = by.pop((i, c))
            ranks, logs = zip(*rows, strict=True)
            if (
                len(logs) != n
                or len(set(ranks)) != n
                or np.median(logs, axis=0).tolist() != median
            ):
                raise ValueError("Changed observations")
            points = [physical(c, r) for r in logs]
            local[starts[i] + j] = (np.asarray(ranks), np.asarray(points), c)
            shared[c].update(points)
            relaxed[relax(c)].update(points)
    if by or sum(len(x) for x, _, _ in local.values()) != m["stats"]["bundles"]:
        raise ValueError("Lost rows")
    return (
        keys,
        vocab,
        offsets0,
        bank,
        starts,
        local,
        *({k: np.asarray(sorted(v)) for k, v in d.items()} for d in (shared, relaxed)),
    )


def bundles(p, data, book):
    keys, vocab, offsets, bank, starts, local, shared, relaxed = book
    first = {tuple(sorted((a, b))): (a, i) for i, (a, b, _) in enumerate(data[1])}
    groups = []
    for j, (idx, r) in enumerate(zip(p["picks"], p["refined"], strict=True)):
        if not idx or len(keys[j]) == 1:
            continue
        a, b = keys[j]
        nodes, positions = zip(
            *(first[((a, x), (b, y))] for x, y, f in vocab[j][idx]), strict=True
        )
        ranks, points, code = local[r]
        parent = offsets[j] + idx
        option = r - starts[parent]
        if not 0 <= option < len(bank[parent]):
            raise ValueError("Invalid refinement")
        labels, logs, _ = bank[parent][option]
        ops = [p["operations"][i] for i in positions]
        if tuple(labels) != code or tuple(x[2] if x else 0.0 for x in ops) != physical(
            code, logs
        ):
            raise ValueError("Wrong vector")
        groups.append(
            (
                nodes,
                list(map(mark, ops)),
                ranks,
                points,
                shared[code],
                relaxed[relax(code)],
            )
        )
    if sum(len(g[0]) for g in groups) != len(first):
        raise ValueError("Lost command")
    return groups


def hits(points, truth):
    ok = np.ones(len(points), dtype=bool)
    for values, (kind, _, amount, length) in zip(points.T, truth, strict=True):
        if kind != "seam_equal":
            ok &= np.abs(values - amount) * length / (int(kind == "ease") + amount) <= 3
    return ok


def support(mapping, b, groups):
    common = ALL
    flags = [True] * 3
    failed = 0
    for nodes, marks, ranks, local, shared, relaxed in groups:
        if nodes[0] not in mapping:
            continue
        truth = [b[mapping[u]][3] for u in nodes]
        q = min(quality(p, t) for p, t in zip(marks, truth, strict=True))
        if q < 3:
            return None
        if q == 4:
            continue
        failed += 1
        ok = hits(local, truth)
        common &= sum(1 << int(i) for i in ranks[ok])
        if not ok.any():
            flags[0] = False
            if not hits(shared, truth).any():
                flags[1] = False
                if not hits(relaxed, truth).any():
                    flags[2] = False
    return failed, common, flags


def common_match(matrix):
    # Intersect sources along a single component assignment, union over alternatives.
    n = len(matrix)
    states = {0: ALL}
    for row in sorted(matrix, key=lambda a: sum(bool(x) for x in a)):
        nxt = defaultdict(int)
        for mask, ids in states.items():
            for j, values in enumerate(row):
                if not (mask >> j) & 1 and ids & values:
                    nxt[mask | (1 << j)] |= ids & values
        states = nxt
    return bool(states.get((1 << n) - 1, 0))


def assess(p, truth):
    r = dict.fromkeys(FIELDS, 0)
    if "actions" not in p:
        return r
    targets, book = truth
    data = grade.named(p)
    parts = grade.rings(grade.annotated(data, ops=p["operations"]), True)
    q = grade.match(parts, targets)
    r.update(signed=int(q >= 1), directed=int(q >= 3), full=int(q >= 4))
    if q < 3:
        return r
    if q == 4:
        r.update(one=1, local=1, shared=1, relaxed=1)
        return r
    groups = bundles(p, data, book)
    n = len(parts)
    joint = [[0] * n for _ in range(n)]
    possible = np.zeros((3, n, n), dtype=bool)
    cost = np.full((n, n), np.inf)
    for i, a in enumerate(parts):
        for j, b in enumerate(targets):
            for mapping in maps(a, b):
                s = support(mapping, b, groups)
                if s is None:
                    continue
                num, mask, flags = s
                joint[i][j] |= mask
                possible[:, i, j] |= flags
                cost[i, j] = min(cost[i, j], num)
    best = int(cost[linear_sum_assignment(cost)].sum())
    if best < 1:
        raise ValueError("Missed full match")
    values = [
        int(common_match(joint)),
        *[int(bottleneck(z.astype(int)) > 0) for z in possible],
    ]
    if values != sorted(values):
        raise ValueError("Non-nested reach")
    r.update(zip(("one", "local", "shared", "relaxed"), values, strict=True))
    r["single_error" if best == 1 else "multiple_errors"] = 1
    r["minimum"] = best
    return r


def evaluate(items, sig, ref, book):
    draw, score = items
    if score["input"][prev.phys.STUDY] != sig[prev.phys.STUDY]:
        raise ValueError("Different plans")
    data = grade.structure(json.loads(ref["geometry_text"]))
    truth = grade.rings(
        grade.annotated(data, truth=grade.expected(*grade.reference(ref))), True
    )
    results = {}
    cache = {}
    for k, p in draw["plans"].items():
        key = tuple(p.get("refined", ()))
        if key not in cache:
            cache[key] = assess(p, (truth, book))
        z = cache[key]
        old = score["physical"]["outputs"][k]
        if (z["signed"], z["directed"], z["full"]) != (
            old["oriented"],
            old["directed"],
            old["full"],
        ):
            raise ValueError("Replay failed")
        results[k] = z
    new = results["counts"]["directed"] and not results["shape"]["directed"]
    return {
        **{k: score[k] for k in ("unseen", "novel")},
        "new": bool(new),
        "outputs": results,
    }


def tables(rows):
    table = []
    for group, n in {**grade.SIZES, "new": 6, "new_unseen": 2}.items():
        seq = [r for r in rows if group == "all" or all(r[k] for k in group.split("_"))]
        if len(seq) != n:
            raise ValueError("Group mismatch")
        for arm in pred.ARMS:
            table.append(
                {
                    "group": group,
                    "arm": arm,
                    "n": n,
                    **{m: sum(r["outputs"][arm][m] for r in seq) for m in FIELDS},
                }
            )
    return {"cycle_amount_support.csv": table}


def run(root, paired, refs, data, full, published):
    cfg = read(root / prev.STUDY / "protocol.json")
    fit = root / "regional_fit/all/done.json"
    if not (
        cfg["code"] == digest(Path(prev.__file__))
        and digest(paired / "paired.json") == cfg["paired"]
        and digest(refs) == cfg["refs"]
        and digest(data / "protocol.json") == cfg["data"]
        and digest(fit) == pred.height.fit.FIT
    ):
        raise ValueError("Input drift")
    book = inventory(data, paired, cfg, read(fit))
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "sources": [digest(fit), digest(root / prev.STUDY / "protocol.json")],
        "archives": {prev.phys.STUDY: DRAW, prev.STUDY: GRADE},
        "helpers": pred.dec.signature(
            (
                "audit_seam_menus",
                "audit_ordered_instructions",
                "read_bundle_roles",
                "train_typed_links",
                "boundary_bundles",
                "score_rule_recovery",
            )
        ),
    }
    pop = grade.cohort(paired, refs)

    def process(i, items, sig):
        return evaluate(items, sig, pop[i - 1], book)

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    for k in ("--full", "--published"):
        p.add_argument(k, action="store_true")
    run(**vars(p.parse_args()))
