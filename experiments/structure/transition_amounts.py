"""Test intact observed and interpolated command vectors on fixed S455 layouts."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from audit_seam_menus import maps
from predict_stitch_program import digest, read
from read_bundle_roles import emit
from seam_fragments import signature

from experiments.structure import rank_observed_vectors as archive
from experiments.structure import transition_vocabulary as base

STUDY = "transition_amounts"
SPEC = Path("docs/transition-amounts.md")
RECORD = "01276fc546221adb6241ae38ff6992136ab49195861dcc123006add7e1178204"
ARMS = ("median", "compact", "local", "path", "shared", "union")
ordered = base.ordered


def physical(c, logs):
    return tuple(
        emit((x - 2 if x > 4 else x, r), 0)[2] if x else 0.0
        for x, r in zip(c, logs, strict=True)
    )


def dictionary(model, data, paired, cfg):
    search = archive.pred.decoder(model)
    compact, full = archive.rebuild(model, search, data, paired, cfg)
    sizes = [sum(map(len, b)) for b in (model["bank"], compact, full)]
    if sizes != [3207, 13933, 42616]:
        raise ValueError("Training inventory changed")
    print("vectors", sizes, flush=True)
    lookup = {}
    shared = defaultdict(set)
    values = {}
    for j, key in enumerate(search.keys):
        if len(key) != 2:
            continue
        for p, v in enumerate(search.vocab[j]):
            if not p:
                continue
            idx = search.offsets[j] + p
            entries = model["bank"][idx]
            links = [((key[0], i), (key[1], k)) for i, k, _ in v]
            lookup[j, p] = (links, entries)
            banks = []
            for bank in (compact, full):
                groups = defaultdict(set)
                for c, logs, _ in bank[idx]:
                    groups[tuple(c)].add(physical(c, logs))
                banks.append(groups)
            small, large = banks
            rows = []
            for label, center, _ in entries:
                c = tuple(label)
                if not physical(c, center) in small[c] or not small[c] <= large[c]:
                    raise ValueError("Lost vector")
                shared[c].update(large[c])
                rows.append((np.array(sorted(small[c])), np.array(sorted(large[c])), c))
            values[j, p] = rows
    union = {k: np.array(sorted(v)) for k, v in shared.items()}
    return lookup, {
        k: [(x, y, union[c]) for x, y, c in rows] for k, rows in values.items()
    }


def segment_hit(points, lo, hi):
    """Intersect per-coordinate parameter intervals on the same segment."""
    if len(points) < 2:
        return False
    a = points[:-1]
    delta = points[1:] - a
    fixed = delta == 0
    span = np.where(fixed, 1.0, delta)
    l = (lo - a) / span
    u = (hi - a) / span
    enter = np.where(fixed, 0.0, np.minimum(l, u)).max(1).clip(min=0.0)
    leave = np.where(fixed, 1.0, np.maximum(l, u)).min(1).clip(max=1.0)
    possible = ~(fixed & ((a < lo) | (a > hi))).any(1)
    return bool(np.any(possible & (enter <= leave)))


def levels(median, truth, choices):
    q = min(ordered.quality(p, t) for p, t in zip(median, truth, strict=True))
    if q != 3:
        return [q] * len(ARMS)
    goal = np.array([t[2] or 0.0 for t in truth])
    gain = np.array(
        [
            0.0 if t[0] == "seam_equal" else t[3] / (t[2] + int(t[0] == "ease"))
            for t in truth
        ]
    )
    if not np.isfinite(gain).all() or np.any(gain < 0):
        raise ValueError("Invalid receiver")

    def hit(points):
        return bool(np.any((np.abs(points - goal) * gain <= 3).all(1)))

    small, local, shared = choices
    a = hit(small)
    b = a or hit(local)
    tol = np.divide(3.0, gain, out=np.full_like(goal, np.inf), where=gain > 0)
    c = b or segment_hit(local, goal - tol, goal + tol)
    d = b or hit(shared)
    return [3, 3 + int(a), 3 + int(b), 3 + int(c), 3 + int(d), 3 + int(c or d)]


def per_map(mapping, target, groups):
    best = np.full((3, len(ARMS)), 4)
    for nodes, options, forced, choices in groups:
        if nodes[0] not in mapping:
            continue
        truth = [target[mapping[u]][3] for u in nodes]
        z = np.array(
            [
                levels(row, truth, opts)
                for row, opts in zip(options, choices, strict=True)
            ]
        )
        best = np.minimum(best, np.vstack([z[forced], z.max(0)]))
    return best


def measure(v, r, targets, lookup):
    result = {m: np.zeros((3, len(ARMS)), dtype=int) for m in base.MODES}
    if not r.get("oriented"):
        return result
    data = ordered.named(v)
    links, values = lookup
    groups = base.options(v, data, links)
    choices = [values[j, p] for j, p in enumerate(v["picks"]) if (j, p) in values]
    groups = [(*g, w) for g, w in zip(groups, choices, strict=True)]
    annot = ordered.annotated(data, ops=v["operations"])
    for m in base.MODES:
        if m == "exact" and not r["exact"]:
            continue
        parts = ordered.rings(annot, m == "sewn")
        target = targets[m]
        mat = np.zeros((len(parts), len(target), 3, len(ARMS)), dtype=int)
        if len(parts) != len(target):
            raise ValueError("Component mismatch")
        for i, a in enumerate(parts):
            for j, b in enumerate(target):
                for mapping in maps(a, b):
                    mat[i, j] = np.maximum(mat[i, j], per_map(mapping, b, groups))
        result[m] = np.array(
            [
                [ordered.bottleneck(mat[:, :, i, j]) for j in range(len(ARMS))]
                for i in range(3)
            ]
        )
    return result


def assess(items, sig, ref, lookup):
    d, h, g, prev = items
    if any(prev["input"][k] != sig[k] for k in sig if k != base.STUDY):
        raise ValueError("Unpaired plans")
    target = ordered.annotated(
        ordered.structure(json.loads(ref["geometry_text"])),
        truth=ordered.expected(*ordered.reference(ref)),
    )
    targets = {m: ordered.rings(target, m == "sewn") for m in base.MODES}
    ids = [d["choices"].index(a) for a in d["order"]["whole"][:3]]
    first = measure(h["plans"]["height"], g["height"], targets, lookup)
    alternatives = [first] + [
        measure(d["plans"][i], g["events"][i], targets, lookup) for i in ids
    ]
    out = {k: prev[k] for k in ("unseen", "novel", "missing", "gains")}
    for arm, plans in (("height", [first]), ("whole", alternatives)):
        out[arm] = {}
        for m in base.MODES:
            z = np.maximum.reduce([p[m] for p in plans])
            if z[:, 0].tolist() != [
                prev[arm][m][k] for k in base.READERS
            ] or not np.array_equal(
                z.clip(max=3), np.broadcast_to(z[:, :1].clip(max=3), z.shape)
            ):
                raise ValueError("S459 grade drift")
            out[arm][m] = z.tolist()
    return out


def tables(rows):
    scores = []
    pairs = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42), ("missing", 26)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Cohort changed")
        for arm in ("height", "whole", "gains"):
            v = [r for r in sub if r["gains"]] if arm == "gains" else sub
            policy = "whole" if arm == "gains" else arm
            for m in base.MODES:
                key = {"group": g, "pool": arm, "resolution": m, "n": len(v)}
                z = np.array([r[policy][m] for r in v])
                hits = z == 4
                for i, k in enumerate(base.READERS):
                    scores.append(
                        {
                            **key,
                            "reader": k,
                            "side": int((z[:, i, 0] >= 3).sum()),
                            **{a: int(hits[:, i, j].sum()) for j, a in enumerate(ARMS)},
                        }
                    )
                a, b = hits[:, 2, 0], hits[:, 2, 2]
                local_gain = b & ~a
                pairs.append(
                    {
                        **key,
                        "recovered": int(local_gain.sum()),
                        "predicted_sufficient": int((local_gain & hits[:, 1, 2]).sum()),
                        "relabel_needed": int((local_gain & ~hits[:, 1, 2]).sum()),
                        "path_only": int((hits[:, 2, 3] & ~hits[:, 2, 4]).sum()),
                        "shared_only": int((hits[:, 2, 4] & ~hits[:, 2, 3]).sum()),
                        "both": int((~b & hits[:, 2, 3] & hits[:, 2, 4]).sum()),
                        "mixed_only": int(
                            (hits[:, 2, 5] & ~hits[:, 2, 3] & ~hits[:, 2, 4]).sum()
                        ),
                    }
                )
    return {
        "transition_amount_scores.csv": scores,
        "transition_amount_pairs.csv": pairs,
    }


def run(root, paired, refs, data, full, published):
    torch.set_num_threads(1)
    pred = base.pred
    pred.store.old.private(root)
    cfg = read(root / base.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    if not (
        cfg["paired"] == digest(paired / "paired.json")
        and cfg["refs"] == digest(refs)
        and cfg["code"] == digest(Path(base.__file__))
        and digest(path) == pred.pred.base.fit.FIT
    ):
        raise ValueError("Changed inputs")
    lookup = dictionary(read(path), data, paired, cfg)
    cohort = ordered.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "training": digest(data / "protocol.json"),
        "archives": {
            pred.STUDY: base.DRAW,
            pred.pred.base.STUDY: pred.pred.CONTROL,
            base.prior.STUDY: base.GRADE,
            base.STUDY: RECORD,
        },
        "modules": [
            digest(Path(v.__file__)) for v in (base, pred.store, archive, archive.pred)
        ],
        "helpers": signature(
            (
                "audit_seam_menus",
                "read_bundle_roles",
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
                "stitch_topology",
                "boundary_bundles",
                "train_typed_links",
            )
        ),
    }
    if full:
        pred.store.old.base.check(root / STUDY, "first")
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: assess(items, sig, cohort[i - 1], lookup),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
