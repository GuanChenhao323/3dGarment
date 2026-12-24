"""Test reference-directed reach across signed correspondences on generated 8B drawings."""

import argparse
from pathlib import Path

import numpy as np
import seam_reach as reach
from predict_stitch_program import digest, read, record_json
from solve_local_seam_graph import solve_local

from experiments.structure import signed_panel_cost as old

SPEC = Path("docs/signed-panel-reach.md")
STUDY = "signed_panel_reach"
SOURCE = "37c7617ddf5ec86f3d79fe62b502a65f67a0a4b20e2f99ac160b846337fc83a7"
base = old.base
rule = old.rule
graph = old.graph
EPS = old.bench.EPS
p = old.prev.p


def feasible(raw, system, commands, labels, budget):
    pins = reach.locked(raw)
    intervals = {
        u: reach.length_interval(
            raw.edge(u), *[0 if x in pins else budget for x in reach.vertices(raw, u)]
        )
        for u in system[2]
    }

    def test(mapping):
        ok = fit = True
        for u, w in mapping.items():
            v = system[2][u][0]
            if u > v:
                continue
            kind, donor, r, len_ref = labels[rule.pair(w, mapping[v])]
            a, b = (u, v) if w == donor else (v, u)
            if (
                reach.floor_error([kind, a, b, r], intervals[a], intervals[b])
                > 3.000001
            ):
                fit = False
            op = commands[rule.pair(a, b)]
            if not rule.agreement(kind, r, len_ref, op, a).get("three"):
                ok = False
        return ok, fit

    return test


def transfer(raw, labels, mapping):
    calls = []
    for s in raw.stitches:
        a, b = tuple(s.a), tuple(s.b)
        x, y = mapping[a], mapping[b]
        kind, donor, r, _ = labels[rule.pair(x, y)]
        if donor == y:
            a, b = b, a
        elif donor != x:
            raise ValueError("Different donor")
        calls.append([kind, a, b] if kind == "seam_equal" else [kind, a, b, r])
    return sorted(calls, key=lambda t: rule.pair(*t[1:3]))


def screen(raw, ops, target, prior):
    gt, _ = target
    a, b = graph.system(raw), graph.system(gt)
    labels = rule.expected(*target)
    left, right = [old.metrics._geoms(z, 2.0, "centroid") for z in (raw, gt)]
    price = {
        (x.name, y.name): old.metrics.chamfer_2d(x.samples, y.samples)
        for x in left
        for y in right
    }
    commands = {rule.pair(*op[1:3]): op for op in ops}
    data = {}
    for budget in (0, 10):
        test = feasible(raw, a, commands, labels, budget)
        results = old.solve(a, b, price, test)
        for k in old.MODES:
            x = results[k]
            earlier = prior["minima"][k]
            if k in ("rules", "order"):
                if (x is None) != (earlier is None) or (
                    x and abs(x[0] - prior["base"] - earlier["excess"]) > EPS
                ):
                    raise ValueError("Changed order or rules")
                continue
            if (
                budget
                and earlier
                and (x is None or x[0] - prior["base"] > earlier["excess"] + EPS)
            ):
                raise ValueError("Lost final witness")
            name = k + str(budget)
            if x is None:
                if budget and data[k + "0"] is not None:
                    raise ValueError("Nonmonotone")
                data[name] = None
                continue
            total, panels, mapping = x
            if budget and data[k + "0"] and total > data[k + "0"]["cost"] + EPS:
                raise ValueError("Cost increased with budget")
            actions = transfer(raw, labels, mapping)
            if reach.impossible(raw, actions, budget) or (
                k == "both" and not test(mapping)[0]
            ):
                raise ValueError("Invalid selected assignment")
            data[name] = {
                "cost": total,
                "panels": panels,
                "map": sorted(mapping.items()),
                "ops": actions,
            }
    return data


def inspect(raw, final, selected, target):
    actions = selected["ops"]

    def failures(z):
        errors = [base.residual(z, u) for u in actions]
        if not np.isfinite(errors).all():
            raise ValueError("Nonfinite residuals")
        return sum(int(e > 3) for e in errors)

    record = {"raw": failures(raw), "generated": failures(final)}
    try:
        y = solve_local(raw, actions)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
        return {**record, "failed": str(exc)}
    move = base.displacement(raw, y)
    if move > 10.00001:
        raise ValueError("Displacement exceeded")
    _, info = base.intent_transfer(y, *target)
    panels = {u: v for u, v, _ in info["matching"]["pairs"]}
    links = info["per_stitch"]
    m, wrong, n = old.evaluator.signed.address(y, target[0], links)
    complete = n == len(actions)
    same = (
        complete
        and not wrong
        and panels == selected["panels"]
        and m == dict(selected["map"])
    )
    return {
        **record,
        "supplied": failures(y),
        "motion": move,
        "vertices": {k: v.vertices.tolist() for k, v in y.panels.items()},
        "complete": int(complete),
        "same": int(same),
        "post": links,
    }


def one(k, text, item, ref, prior, guard, choice):
    if not prior:
        return None
    raw = base.parse_output(text, k)[0]
    final, ops = base.reconstruct(
        raw, item["variants"], "emitted" if k == "program" else "procedure"
    )
    if k == "program":
        v = guard["methods"]["emitted"]
        sel = v["least"] if v["trigger"] else choice["methods"]["emitted"]
        final = p.proj.restore(raw, final, {tuple(i) for i in sel["keep"]})
    target = base.reference(ref)
    plans = screen(raw, ops, target, prior)
    trial = (
        inspect(raw, final, plans["length10"], target) if plans["length10"] else None
    )
    return {"group": prior["group"], "plans": plans, "trial": trial}


def summarize(seq):
    n = len(seq)
    trials = [r["trial"] for r in seq if r["trial"]]
    ok = [t for t in trials if "failed" not in t]
    passed = [t for t in ok if t["supplied"] == 0]
    same = sum(t["same"] for t in passed)
    return {
        "n": n,
        **{
            k: sum(bool(r["plans"][k]) for r in seq)
            for k in ("length0", "length10", "both0", "both10")
        },
        "excluded": n - len(trials),
        "failed": len(trials) - len(ok),
        "raw": sum(t["raw"] == 0 for t in trials),
        "generated": sum(t["generated"] == 0 for t in trials),
        "supplied": len(passed),
        "supplied_gain": sum(t["generated"] != 0 for t in passed),
        "supplied_loss": sum(
            t["generated"] == 0 and t.get("supplied") != 0 for t in trials
        ),
        "complete": sum(t["complete"] for t in ok),
        "same": sum(t["same"] for t in ok),
        "pass_complete": sum(t["complete"] for t in passed),
        "pass_same": same,
        "priority": "geometry"
        if 2 * (n - len(trials)) >= n
        else "assignment"
        if 2 * len(passed) >= len(trials) and 2 * same < len(passed)
        else "execution",
    }


def tables(rows):
    if [v["rank"] for v in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    out = []
    for k, ns in (("program", (126, 40, 16)), ("geometry", (141, 34, 14))):
        for g, n in zip(("complete", "panel", "edge"), ns, strict=True):
            seq = [r[k] for r in rows if r[k] and r[k]["group"] == g]
            if len(seq) != n:
                raise ValueError("Changed subset")
            out.append({"arm": k, "group": g, **summarize(seq)})
    return {"signed_reach.csv": out}


def run(val, adr, refs, root, published):
    base.private(root)
    hashes, get, _, cases, texts, truth = base.load_sources(val, adr, refs)
    prior = root / old.STUDY
    idx = p.src.bind(prior, SOURCE)
    stamp0 = read(prior / "protocol.json")
    if (
        stamp0["sources"] != hashes
        or stamp0["reference"] != digest(refs)
        or stamp0["archives"] != old.ARCHIVES
    ):
        raise ValueError("Changed source")
    paths = [(root / k, p.src.bind(root / k, h)) for k, h in old.ARCHIVES.items()]
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prior": SOURCE,
        "helpers": [
            digest(Path(x.__file__))
            for x in (old, reach, p.proj, base, old.metrics, rule, graph)
        ],
        "execution": base.signature(
            ("solve_local_seam_graph", "repair_rectangular_panels")
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if stamp != read(out / "protocol.json"):
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            z = base.archive(prior, idx, i)
            draw, _, sig = get(i)
            if (
                z["input"] != [f[key] for _, f in paths]
                or base.archive(*paths[3], i)["input"][2:]
                != [sig["grade8"], sig["draw8"]]
                or cases[i - 1]["design_id"] != truth[i - 1]["design_id"]
            ):
                raise ValueError("Unpaired design")
            guard, choice = [base.archive(*paths[j], i) for j in (4, 5)]
            row = {"rank": i, "input": idx[key]}
            for k in old.ARMS:
                row[k] = one(
                    k,
                    texts[k][i - 1],
                    draw["drawings"][k],
                    truth[i - 1],
                    z[k],
                    guard,
                    choice,
                )
            rows.append(row)
            if i % 50 == 0:
                print(i, flush=True)
        p.writer.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
