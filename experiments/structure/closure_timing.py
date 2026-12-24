"""Separate request errors from geometric barriers before and after closure."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from compare_visible_repairs import pair
from free_pair_readout import project
from guard_cut_geometry import failures
from minimum_seam_radius import isolated
from neutral_radius import evaluate as hard_test
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from solve_local_seam_graph import residual
from witness_closure import generate

from experiments.structure import audit_novel_counts as old
from experiments.structure import chord_transfer as prior
from experiments.structure import draw_novel_counts as model
from sewable.gen.stitch_program import compact

STUDY = "closure_timing"
SPEC = Path("docs/closure-timing.md")
ARCHIVES = {
    prior.STUDY: "ab78f008202e97a45b8fd96aed49c91013622b36a7e7ac6c698a5d8ba0ab544e",
    prior.swap.STUDY: prior.ARCHIVES[prior.swap.STUDY],
    "draw": prior.ARCHIVES["draw"],
    "plans": model.ARCHIVES["plans"],
    "reference_cross": "504be25bc8205f04ddc4508d5d99373d462ab8299e2dfe54d316108a45085bbd",
}
ARMS = ("baseline", "late", "amount", "gather", "full")
KINDS = ("seam_equal", "ease", "gather")
BARRIERS = ("endpoint", "direction", "coupled", "feasible")
ROOTS = ("predicted", "amount", "gather", "full")


def policies(stitches, codes, ops):
    rules = {k: [] for k in ROOTS}
    for (a, b, _), pred, op in zip(stitches, codes, ops, strict=True):
        if pair(a, b) != pair(*op[1:3]) or (pred and pred[0] != "gather"):
            raise ValueError("Changed address or original command")
        side = int(tuple(b) == tuple(op[1]))
        truth = 0 if op[0] == "seam_equal" else [op[0], side, op[3]]
        gather = truth if op[0] == "gather" else 0
        amount = gather if pred and gather and pred[1] == side else pred
        for k, r in zip(ROOTS, (pred, amount, gather, truth), strict=True):
            rules[k].append(r)
    return rules


def report(p, ops):
    flags = [int(residual(p, op) > 3.0) for op in ops]
    c = Counter(op[0] for op, f in zip(ops, flags, strict=True) if f)
    cut = int(bool(failures(p)))
    return {
        "flags": flags,
        "cut": cut,
        "over": sum(flags),
        "length": int(not any(flags)),
        "ready": int(not cut and not any(flags)),
        **{k: c[k] for k in KINDS},
    }


def classify(p, ops, clean):
    moving, fixed = isolated(p, ops)
    data = {"moving": moving, "fixed": fixed}
    if clean:
        if fixed:
            raise ValueError("Verified witness contradicted")
        return "feasible", data
    if moving:
        return "endpoint", data
    if fixed:
        return "direction", data
    z, proof = hard_test(p, ops)
    if z["feasible"] + z["coupled"] != 1:
        raise ValueError("Contradictory hard test")
    return ("feasible" if z["feasible"] else "coupled"), proof


def intervention(d, ops, base):
    if d["status"] != "ok":
        return {
            "drawing": d,
            "barrier": "invalid",
            "solution": {"status": "generation_rejected"},
        }
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    first = report(p, ops)
    ordered = sorted(ops, key=lambda t: pair(*t[1:3]))
    sol = project({"declared": ordered}, p)["declared"]
    entry = {"drawing": d, "initial": first, "solution": sol}
    clean = bool(first["length"] or (base and base["length"]))
    if sol["status"] == "ok":
        q = model.match.restore(p, **sol["step"])
        entry["solved"] = report(q, ops)
        clean = clean or bool(entry["solved"]["length"])
    entry["barrier"], entry["proof"] = classify(p, ops, clean)
    return entry


def replay(saved, now):
    if any(saved[k] != now[k] for k in ("flags", "cut", "length", "ready", "over")):
        raise ValueError("Original outcome changed")


def evaluate(ctx, i, items, sig, ref):
    prev, swap, draw, plan, source = items
    if (
        prev["input"][1:] != sig[1:3]
        or draw["input"] != sig[3]
        or source["input"] != sig[1:2]
    ):
        raise ValueError("Wrong parent")
    if not prev["eligible"]:
        return {"eligible": 0}
    table = {tuple(a): tuple(b) for a, b in swap["results"]["image"]["witness"]}
    baseline = draw["drawings"][draw["owners"]["joint"]]["entries"]["separate"]
    obj = baseline["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    ops = prior.fixed(p.stitches, table, expected(*reference(ref)))
    rules = policies(obj["stitches"], baseline["rules"], ops)
    owners = {}
    unique = {}
    for k, v in rules.items():
        owners[k] = unique.setdefault(compact(v), k)
    net, x, cls, _, vec, _ = ctx
    t = plan["plans"]["joint"]["actions"]
    ds = generate(
        net,
        x[i - 1 : i],
        t,
        vec,
        cls,
        baseline,
        {k: v for k, v in rules.items() if owners[k] == k},
    )
    q = model.match.restore(p, **baseline["solution"]["step"])
    initial, final = report(p, ops), report(q, ops)
    replay(prev["stages"]["initial"]["free"], initial)
    replay(prev["stages"]["solved"]["free"], final)
    cache = {}
    entries = {}
    for k, d in ds.items():
        prior.src.unchanged(baseline["drawing"], d)
        code = compact(d)
        if code not in cache:
            cache[code] = intervention(d, ops, final if k == "predicted" else None)
        entries[k] = cache[code]
    if entries["predicted"]["initial"] != initial:
        raise ValueError("Changed predicted closure")
    return {
        "eligible": 1,
        "image": prev["image"],
        "miss": prev["miss"],
        "target_pass": source["scores"]["encoded"]["pass"],
        "target_fail": 1 - source["scores"]["encoded"]["pass"],
        "ops": ops,
        "rules": rules,
        "owners": owners,
        "entries": entries,
        "baseline": final,
    }


def entry(r, k):
    name = "predicted" if k in ("baseline", "late") else k
    e = r["entries"][r["owners"][name]]
    return {**e, "solved": r["baseline"]} if k == "baseline" else e


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Wrong ledger")
    out = []
    transitions = []
    for group, n in (
        ("eligible", 177),
        ("miss", 59),
        ("image", 4),
        ("target_pass", 125),
        ("target_fail", 52),
    ):
        sub = [r for r in rows if r.get(group)]
        if len(sub) != n:
            raise ValueError("Changed subset")
        head = {"group": group, "n": n, "seams": sum(len(r["ops"]) for r in sub)}
        for k in ARMS:
            data = [entry(r, k) for r in sub]
            c = Counter(e["barrier"] for e in data)
            fields = {
                "arm": k,
                "invalid": c["invalid"],
                "failed": sum(
                    e["solution"]["status"] == "solver_failed" and k != "baseline"
                    for e in data
                ),
                **{v: c[v] for v in BARRIERS},
            }
            for stage in ("initial", "solved"):
                fields.update(
                    {
                        stage + "_" + f: sum(e[stage][f] for e in data if stage in e)
                        for f in ("length", "ready", "cut", "over", *KINDS)
                    }
                )
            if fields["solved_length"] > c["feasible"]:
                raise ValueError("Missing witness")
            out.append({**head, **fields})
        for a, b in (
            *zip(ARMS[1:], ARMS[:-1], strict=True),
            ("full", "late"),
            ("full", "baseline"),
        ):
            pairs = [
                (entry(r, a).get("solved"), entry(r, b).get("solved")) for r in sub
            ]
            changes = [
                i - j
                for x, y in pairs
                if x and y
                for i, j in zip(x["flags"], y["flags"], strict=True)
            ]
            scores = {
                "paired_seams": len(changes),
                "fixed": changes.count(-1),
                "broken": changes.count(1),
            }
            for metric in ("length", "ready"):
                diff = [
                    (x[metric] if x else 0) - (y[metric] if y else 0) for x, y in pairs
                ]
                scores.update(
                    {metric + "_gain": diff.count(1), metric + "_loss": diff.count(-1)}
                )
            transitions.append({**head, "a": a, "b": b, **scores})
    return {"closure_timing.csv": out, "closure_timing_pairs.csv": transitions}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior_dir,
    trained,
    root,
    paired,
    refs,
    published,
):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    weights = [
        old.digest(p / "done.json") for p in (plain, relations, fit, prior_dir, trained)
    ]
    if weights != old.read(root / "draw" / "protocol.json")["weights"]:
        raise ValueError("Changed weights")
    ctx = model.context(
        features, data, serial, plain, relations, fit, prior_dir, trained, paired
    )
    cohort = old.cohort(paired, refs)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "weights": weights,
        "refs": old.digest(refs),
        "paired": old.digest(paired / "paired.json"),
        "fixed": old.digest(Path(prior.__file__)),
        "helpers": model.signature(
            (
                "witness_closure",
                "draw_cone",
                "draw_panel_vectors",
                "free_pair_readout",
                "free_boundary_lengths",
                "neutral_radius",
                "minimum_seam_radius",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Source drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for p, f in arc]
            items = [old.checked(p, f, i) for p, f in arc]
            z = evaluate(ctx, i, items, sig, cohort[i - 1])
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior_dir",
        "trained",
        "root",
        "paired",
        "refs",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
