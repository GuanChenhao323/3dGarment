"""Local exchange support with directed operations, copied values and calibrated scales."""

import json
from collections import defaultdict
from itertools import pairwise

import numpy as np
from audit_dictionary_scale import Scale
from audit_ordered_instructions import annotated, match, quality, rings
from audit_realized_graphs import named
from boundary_bundles import compile_actions, train_rows
from dictionary_support import Samples
from ordered_dictionary import mark
from predict_stitch_program import digest, read
from read_bundle_roles import emit
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure
from train_typed_links import label_row

from experiments.structure import parent_cover as pc
from experiments.structure.grade_composition import reference_layout
from sewable.gen.stitch_program import compact

LEVEL = {"structure": 1, "role": 3, "copy": 4, "median": 4, "shared": 4}


def norm(k, v):
    return v if len(k) == 1 else tuple((i, j, f % 2) for i, j, f in v)


def training(data, paired, fit, paired_hash, bands):
    keys, vocab, y, offsets = train_rows(data, paired, {"paired": paired_hash}, 10000)
    if (
        compact([keys, vocab]) != compact([fit["keys"], fit["vocab"]])
        or digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Different training bank")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        seq = f["steps"][:, 0]
    labels = np.load(data / "program.npy", allow_pickle=False)
    start = np.cumsum([0] + list(map(len, vocab)))
    col = {k: g for g, k in enumerate(keys)}
    masks = defaultdict(list)
    bag = defaultdict(list)
    rows = []
    for i, (a, b) in enumerate(pairwise(offsets)):
        selections = [
            v[j] for v, j in zip(vocab, y[i].numpy() - start[:-1], strict=True)
        ]
        row = {k: t for k, t in zip(keys, selections, strict=True) if t}
        rows.append(row)
        for k, v in row.items():
            if len(k) == 1:
                masks[k, v].append(i)
        for k, t, logs in label_row(keys, selections, seq[a:b], labels[a:b]):
            bag[int(y[i, col[k]]), t].append((i, logs))
    groups = defaultdict(list)
    occ = {}
    for (k, v), indices in masks.items():
        m = pc.bits(indices)
        groups[k, v].append((v, m, None, None))
        occ[k] = occ.get(k, 0) | m
    count = 0
    for g, (k, options) in enumerate(zip(keys, vocab, strict=True)):
        if len(k) == 1:
            continue
        for h, v in enumerate(options[1:], 1):
            c = start[g] + h
            for entry in fit["bank"][c]:
                samples = Samples(entry, bag.pop((c, tuple(entry[0]))))
                m = pc.bits(samples.ids)
                if m & occ.get(k, 0):
                    raise ValueError("Two decisions from one source")
                occ[k] = occ.get(k, 0) | m
                count += len(samples.ids)
                groups[k, norm(k, v)].append((v, m, samples, Scale(samples)))
    if bag or count != 181942 or set(occ) != set(keys):
        raise ValueError("Incomplete training index")
    return rows, groups, occ, dict(zip(keys, bands, strict=True))


def support(options, k, requirements):
    masks = dict.fromkeys(LEVEL, 0)
    recipes = []
    for v, m, s, scale in options:
        masks["structure"] |= m
        if s is None:
            for key in LEVEL:
                masks[key] |= m
            continue
        med = s.logs[0].tolist()
        recipes.append((m, v, s, med, None))
        scores = [
            quality(mark(c, r, f // 2), q)
            for c, r, (_, _, f), q in zip(s.types, med, v, requirements, strict=True)
        ]
        if min(scores) < 3:
            continue
        masks["role"] |= m
        chosen = None
        if min(scores) == 4:
            masks["median"] |= m
            chosen = med
        else:
            success, solution = scale.choose(requirements)
            if success:
                chosen = solution["log"]
        if chosen is not None:
            masks["shared"] |= m
        good = np.ones(len(s.ids), dtype=bool)
        for j, (kind, _, amount, r) in enumerate(requirements):
            if kind != "seam_equal":
                good &= (
                    abs(s.values[1:, j] - amount) * r / (amount + int(kind == "ease"))
                    <= 3.0
                )
        copied = pc.bits(s.ids[j] for j in np.flatnonzero(good))
        masks["copy"] |= copied
        if copied and chosen is None:
            raise ValueError(f"Lost actual scale on {k}")
        recipes[-1] = (m, v, s, med, chosen)
    return masks, recipes


def complement(rows, a, b, take):
    rest = {}
    for k in rows[a].keys() | rows[b].keys():
        if k in take:
            other = b if take[k] == a else a
            v = rows[other].get(k)
        else:
            if k in rows[a] and k in rows[b]:
                raise ValueError("No absent option")
            v = rows[a].get(k) or rows[b][k]
        if v:
            rest[k] = v
    if not any(len(k) == 2 for k in rest):
        return False
    try:
        compile_actions(rest)
    except ValueError as e:
        if str(e) not in ("Too many actions", "Too many open seams"):
            raise
        return False
    return True


def verify(policy, parents, take, rows, required, recipes, target):
    selected = {k: rows[i][k] for k, i in take.items()}
    if {k: norm(k, v) for k, v in selected.items()} != {
        k: norm(k, v) for k, v in required.items()
    }:
        raise ValueError("Unmet layout")
    actions = compile_actions(selected)
    data = named(
        {"actions": actions, "slots": sorted(k[0] for k in selected if len(k) == 1)}
    )
    mapping = {}
    for k, i in take.items():
        if len(k) == 1:
            continue
        [(v, s, med, chosen)] = [
            (v, s, med, chosen) for m, v, s, med, chosen in recipes[k] if m & (1 << i)
        ]
        if policy == "copy":
            logs = s.logs[s.ids.index(i) + 1]
        elif policy == "shared":
            logs = chosen
        else:
            logs = med
        for (a, b, f), t, r in zip(v, s.types, logs, strict=True):
            u, w = (k[0], a), (k[1], b)
            mapping[(u, w) if f < 2 else (w, u)] = emit(
                (t - 2 if t > 4 else t, float(r)), 0
            )
    operations = [mapping[a, b] for a, b, _ in data[1]]
    score = match(rings(annotated(data, ops=operations), False), target, True, True)
    if score < LEVEL[policy]:
        raise ValueError(f"Recompilation failed for {policy}, score {score}")
    return {
        "parents": [i + 1 for i in parents],
        "take": [take[k] + 1 for k in sorted(required)],
        "score": score,
        "operations": operations,
    }


def analyze(lib, ref, novel):
    rows, groups, occupied, band = lib
    obj = json.loads(ref["geometry_text"])
    required = reference_layout(obj)
    truth = annotated(structure(obj), truth=expected(*reference(ref)))
    target = rings(truth, False)
    masks = {policy: {} for policy in LEVEL}
    recipes = {}
    for k, v in required.items():
        req = [truth[1][k[0], a][2] for a, _, _ in v] if len(k) == 2 else []
        support_by_policy, recipes[k] = support(groups.get((k, norm(k, v)), ()), k, req)
        for policy, m in support_by_policy.items():
            masks[policy][k] = m

    def allowed(a, b, take):
        return complement(rows, a, b, take)

    results = {}
    for policy, needs in masks.items():
        z = results[policy] = {}
        selected = pc.cover(needs.values())
        if selected is None:
            continue
        take = {k: next(i for i in selected if v & (1 << i)) for k, v in needs.items()}
        z["free"] = verify(policy, selected, take, rows, required, recipes, target)
        if len(selected) <= 2:
            choice = pc.reciprocal(needs, rows, occupied, allowed)
            if choice is not None:
                z["exchange"] = verify(policy, *choice, rows, required, recipes, target)
                if novel:
                    case = pc.regional(needs, rows, occupied, band, allowed)
                    if case is not None:
                        z["regional"] = {
                            **verify(
                                policy, *case[:2], rows, required, recipes, target
                            ),
                            "cut": case[2],
                        }
    return results
