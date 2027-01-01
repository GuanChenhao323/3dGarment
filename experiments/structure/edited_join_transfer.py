"""Measure original seam recovery on sets identified by independent native edits."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from score_rule_recovery import score

from experiments.structure import edit_address_capacity as cap
from experiments.structure import grade_gather_answer as height
from experiments.structure import paired8_direction as archive
from sewable.gen.stitch_program import compact

prior = cap.prior
ordered = prior.ordered
base = archive.base
ARMS = base.ARMS
FIELDS = (
    "mapped",
    "oriented",
    "role",
    "command",
    "satisfied",
    "stable",
    "correct_stable",
)
METRICS = ("stable", "correct_stable")


def bind(s, truth, link):
    """Map reference donor first regardless of predicted stitch serialization."""
    a, b = map(tuple, link["gt"])
    kind, donor, value, length = truth[ordered.pair(a, b)]
    if kind != link["type"] or tuple(donor) not in (a, b):
        raise ValueError("Conflicting truth")
    x, y = tuple(s.a), tuple(s.b)
    if a != tuple(donor):
        a, b = b, a
        x, y = y, x
    return (a, b), [kind, x, y, value], length


def transfer(p, gt, truth, links):
    _, wrong, n = archive.address(p, gt, links)
    table = {}
    for j, (s, l) in enumerate(zip(p.stitches, links, strict=True)):
        if l["gt"] is None:
            continue
        if l["source"] != "gt_match":
            raise ValueError("Nonindependent match")
        k, instruction, L = bind(s, truth, l)
        if instruction[0] == "gather":
            table[k] = (j, j not in wrong, instruction, L)
    return table, n


def assess(table, q, ops, before, after):
    issued = {ordered.pair(*o[1:3]): o for o in ops}
    if len(issued) != len(ops):
        raise ValueError("Duplicate request")
    sets = {k: set() for k in FIELDS}
    for address, (j, flip, ref, length) in table.items():
        sets["mapped"].add(address)
        if not flip:
            continue
        sets["oriented"].add(address)
        if q is None:
            continue
        kind, a, b, value = ref
        pred = issued.get(ordered.pair(a, b))
        ok = ordered.agreement(kind, value, length, pred, a)
        if ok.get("side"):
            sets["role"].add(address)
        if ok.get("three"):
            sets["command"].add(address)
        if base.residual(q, ref) <= 3:
            sets["satisfied"].add(address)
            if after[j]["stitch"] != j:
                raise ValueError("Reordered projection")
            if before[j]["gt"] == after[j]["gt"]:
                sets["stable"].add(address)
                if ok.get("three"):
                    sets["correct_stable"].add(address)
    return sets


def paired_results(i, ref, gt, graph, truth, source):
    _, get, raw, cohort, texts, models = source
    if (
        any(cohort[i - 1][k] != ref[k] for k in ("garment_id", "design_id", "images"))
        or models[i - 1] != ref
    ):
        raise ValueError("Different image")
    draw, grade, _ = get(i)
    ready = base.survivors(i, draw, grade, raw, cohort[i - 1], texts, ref)
    result = {}
    for model in ("geometry", "program"):
        proof = grade["proof"][model]
        methods = [a for a in ARMS if a.startswith(model + "_")]
        if not proof:
            if not grade["results"][model + "_equal"]["generation_rejected"]:
                raise ValueError("Missing justification")
            for arm in methods:
                result[arm] = (assess({}, None, [], [], []), 0, 1, 0)
            continue
        p, emitted, _ = base.parse_output(texts[model][i - 1], model)
        links = proof["initial"]
        table, n = transfer(p, gt, truth, links)
        if n != int(raw[i, model]["matched"]):
            raise ValueError("Different initial matching")
        variants = draw["drawings"][model]["variants"]
        for arm in methods:
            policy = arm.split("_")[1]
            israw = policy == "raw"
            g = None if israw else grade["results"][arm]
            failed = not israw and (g["solver_failed"] or g["relation_rejected"])
            if failed:
                q, ops, after = None, [], []
            elif israw:
                q, ops, after = p, [], links
            else:
                q, ops = base.reconstruct(p, variants, policy)
                if policy == "emitted" and compact(ops) != compact(emitted):
                    raise ValueError("Emission drift")
                k = proof["post"][policy].get("owner", policy)
                after = proof["post"][k]["correspondence"]
                archive.address(q, gt, after)
                check = score(
                    truth, [(s.a, s.b, s.flip) for s in p.stitches], ops, links
                )
                if check["gather"]["three"] != g["gather"] or g["matched"] != n:
                    raise ValueError("Replayed command mismatch")
            result[arm] = (
                assess(table, q, ops, links, after),
                int(arm in ready),
                0,
                int(failed),
            )
    return result


def height_result(root, indices, i, gt, truth, g):
    store = height.store.old
    keys = list(indices)
    d, r = [store.checked(root / k, indices[k], i) for k in keys]
    name = f"case_{i:03d}.json"
    if (
        r["input"][keys[0]] != indices[keys[0]][name]
        or d["input"][prior.ask.HEIGHT] != g["input"][prior.ask.HEIGHT]
    ):
        raise ValueError("Height layout changed")
    owner = d["owners"]["coupled_image"]
    entry = d["drawings"][owner]
    p = base.parse_output(compact(entry["drawing"]["geometry"]), "geometry")[0]
    links = r["proof"][owner]["initial"]["correspondence"]
    mapped, n = transfer(p, gt, truth, links)
    if n != r["scores"]["coupled_image"]["raw"]["matched"]:
        raise ValueError("Different Coupled map")
    return set(mapped), {k for k, v in mapped.items() if v[1]}


def across(rows, mode, group, pilot):
    sub = [r for r in rows if group == "unseen" or r["novel"]]
    edits = [[y for k, y in r["events"] if k == mode and y] for r in sub]
    denom = np.array(list(map(len, edits)))
    ids = {
        "endpoint": mode,
        "group": group,
        "designs": len(sub),
        "edits": int(denom.sum()),
    }
    maps = Counter()
    for r, changes in zip(sub, edits, strict=True):
        for y in changes:
            named = all(pred in r["named"] for pred in map(cap.pair, y))
            matched = y <= r["height"][0]
            maps[
                ("neither", "geometry", "named", "both")[int(named) * 2 + int(matched)]
            ] += 1
            maps["oriented"] += int(y <= r["height"][1])
    assignment = {
        **ids,
        **{k: maps[k] for k in ("neither", "geometry", "named", "both", "oriented")},
    }
    totals = []
    values = {}
    for arm in ARMS:
        z = Counter()
        for r, changes in zip(sub, edits, strict=True):
            sets, v, bad, failed = r["models"][arm]
            z["verified_designs"] += v
            z["rejected_designs"] += bad
            z["failed_designs"] += failed
            z["rejected_edits"] += bad * len(changes)
            z["verified_edits"] += v * len(changes)
            z["none"] += sum(y.isdisjoint(sets["mapped"]) for y in changes)
            z["partial"] += sum(
                bool(y & sets["mapped"]) and not y <= sets["mapped"] for y in changes
            )
        for m in FIELDS:
            groups = [
                [int(y <= r["models"][arm][0][m]) for y in changes]
                for r, changes in zip(sub, edits, strict=True)
            ]
            values[arm, m] = groups
            z[m] = sum(map(sum, groups))
            if m in METRICS:
                z[m + "_designs"] = sum(map(any, groups))
        totals.append({**ids, "arm": arm, **z})
    pairs = []
    if not pilot:
        w = np.random.default_rng(1212).multinomial(
            len(sub), np.full(len(sub), 1 / len(sub)), size=10000
        )
        if (w @ denom).min() < 1:
            raise ValueError("No edits")
        for a, c in [
            ("program_emitted", "program_procedure"),
            ("program_emitted", "geometry_procedure"),
            ("program_emitted", "program_equal"),
            ("program_emitted", "program_raw"),
            ("geometry_procedure", "geometry_raw"),
        ]:
            for m in METRICS:
                if m == "correct_stable" and c.endswith("_raw"):
                    continue
                d = [
                    [x - y for x, y in zip(aa, bb, strict=True)]
                    for aa, bb in zip(values[a, m], values[c, m], strict=True)
                ]
                delta = np.asarray(list(map(sum, d)))
                low, high = np.quantile((w @ delta) / (w @ denom), [0.025, 0.975])
                pairs.append(
                    {
                        **ids,
                        "arm": a,
                        "control": c,
                        "metric": m,
                        "gain": sum(v.count(1) for v in d),
                        "loss": sum(v.count(-1) for v in d),
                        "delta_ppm": round(1e6 * delta.sum() / denom.sum()),
                        "lo_ppm": round(1e6 * low),
                        "hi_ppm": round(1e6 * high),
                    }
                )
    return totals, pairs, assignment


def run(root, paired, refs, source, val, addr, full, published):
    prior.ask.pred.store.old.private(root)
    models = base.load_sources(val, addr, refs)
    h = height.draw.timing
    indices = {
        k: height.store.old.bind(root / k, v)
        for k, v in (
            (h.draw.STUDY, h.ARCHIVES[h.draw.STUDY]),
            (height.past.STUDY, height.old.HISTORY),
        )
    }
    rows = []
    capacity = []
    for i, a, q, p, ref, g in prior.inputs(root, paired, refs, source, full):
        case = prior.evaluate(a, q, p, ref, g)
        capacity.extend(cap.events(i, case, p, g["novel"]))
        gt, graph = ordered.reference(ref)
        truth = ordered.expected(gt, graph)
        rows.append(
            {
                "novel": g["novel"],
                "events": case[-1],
                "height": height_result(root, indices, i, gt, truth, g),
                "named": {cap.pair((x, y)) for x, y, _ in ordered.named(p)[1]},
                "models": paired_results(i, ref, gt, graph, truth, models),
            }
        )
    if full and render(cap.table(capacity)) != cap.REPORT.read_bytes():
        raise ValueError("Different scopes")
    scores = []
    pairs = []
    maps = []
    for endpoint in prior.MODES:
        for group in ("unseen", "novel"):
            summary, contrasts, reassignment = across(rows, endpoint, group, not full)
            scores.extend(summary)
            pairs.extend(contrasts)
            maps.append(reassignment)
    result = {"scores": scores, "maps": maps}
    if full:
        result["pairs"] = pairs
    payload = {
        "edited_join_" + k + ".csv": render(v).decode("ascii")
        for k, v in result.items()
    }
    if full and published:
        for name, csv in payload.items():
            if Path("reports", name).read_bytes() != csv.encode("ascii"):
                raise ValueError("Change to published scores")
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "source", "val", "addr"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
