"""Locate the gains and losses from each additional second-reader switch."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json

from experiments.structure import grade_second_estimate as g

m = g.residual
src = g.src
base = src.base
proj = src.src
SPEC = Path("docs/advice-neighbors.md")
STUDY = "advice_neighbors"
ARCHIVES = {
    g.STUDY: "629921a0cf7051a5af0762df46943470f7f18b6542ab3d368dff91956d8f72bc",
    proj.STUDY: src.BLIND,
}
KINDS = ("trigger", "neighbor", "separate")
METRICS = ("n", "gain", "loss", "added", "avoided", "better", "worse")


def partition(scopes, triggers):
    reach = set(triggers)
    while True:
        vertices = set().union(*(scopes[j] for j in reach))
        fresh = {i for i, s in enumerate(scopes) if s & vertices} - reach
        if not fresh:
            break
        reach.update(fresh)
    return [
        "trigger" if i in triggers else "neighbor" if i in reach else "separate"
        for i in range(len(scopes))
    ]


def compare(a, b):
    k = b["fixed"] - a["fixed"]
    h = b["broken"] - a["broken"]
    d = b["saved"] - a["saved"]
    return {
        "n": 1,
        "gain": max(k, 0),
        "loss": max(-k, 0),
        "added": max(h, 0),
        "avoided": max(-h, 0),
        "better": max(d, 0),
        "worse": max(-d, 0),
    }


def details(text, arm, drawing, truth, links, pick, grade):
    p = base.parse_output(text, arm)[0]
    q, ops = base.reconstruct(p, drawing["variants"], src.ARMS[arm])
    _, aux = base.reconstruct(p, drawing["variants"], src.AUX[arm])
    u = pick["minimum"]
    if u["choice"] == "mixed":
        z = proj.restore(p, q, {tuple(k) for k in u["selected"]})
    else:
        z = {"raw": p, "projected": q}[u["choice"]]
    a, b, c = (proj.errors(y, aux) for y in (p, q, z))
    if (
        src.decide(False, proj.veto(q, p), a, b, c) != grade["choice"]
        or grade["choice"]["cut"]
    ):
        raise ValueError("Changed selection")
    triggers = set(np.flatnonzero((a <= 3) & (b > 3) & (c <= 3)).tolist())
    if not triggers:
        raise ValueError("Missing trigger")
    moved = proj.travel(q, z).keys()
    scopes = [
        {(n, int(i)) for ref in op[1:3] for n, i in proj.vertices(p, ref)} & moved
        for op in ops
    ]
    groups = partition(scopes, triggers)
    gt, graph = truth
    refs = m.recover(p, gt, m.rule.expected(gt, graph), links)
    start, full, alt = (m.evaluate(y, refs) for y in (p, q, z))
    rec = []
    check = [Counter(), Counter()]
    for op, other, group in zip(ops, aux, groups, strict=True):
        key = src.pair(*op[1:3])
        if key != src.pair(*other[1:3]):
            raise ValueError("Wrong operands")
        if key not in refs:
            rec.append([group, "unmatched", {"n": 1}])
            continue
        t = refs[key]
        label = "_".join(
            ("ok" if m.category(o, t) == "correct" else "wrong") for o in (op, other)
        )
        v, w = [m.changes(start[key], target[key]) for target in (full, alt)]
        check[0].update(v)
        check[1].update(w)
        rec.append([group, label, compare(v, w)])
    for j, name in enumerate(("projected", "minimum")):
        expected = dict(zip(g.FIELDS, grade["values"][name], strict=True))
        if check[j]["matched"] != len(refs) or any(
            abs(check[j][k] - expected[k]) > 1e-7
            for k in ("fixed", "broken", "repair", "harm", "saved")
        ):
            raise ValueError("Changed directed result")
    return rec


def summarize(group):
    return {
        "repair": group["gain"] - group["loss"],
        "harm": group["added"] - group["avoided"],
        "saved": group["better"] - group["worse"],
    }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    out = []
    check = []
    for arm, n in (("program", 70), ("geometry", 12)):
        sub = [r[arm] for r in rows if r[arm] and r[arm]["extra"]]
        if len(sub) != n:
            raise ValueError("Unexpected switches")
        overall = Counter()
        connected = Counter()
        for kind in KINDS:
            for label in (
                "all",
                "unmatched",
                "ok_ok",
                "ok_wrong",
                "wrong_ok",
                "wrong_wrong",
            ):
                total = Counter()
                designs = 0
                for r in sub:
                    cases = [
                        u
                        for k, l, u in r["records"]
                        if k == kind and (label == l or label == "all")
                    ]
                    designs += int(bool(cases))
                    for case in cases:
                        total.update(case)
                out.append(
                    {
                        "arm": arm,
                        "group": kind,
                        "correct": label,
                        "designs": designs,
                        **{k: total[k] for k in METRICS[:-2]},
                        "better_um": round(1000 * total["better"]),
                        "worse_um": round(1000 * total["worse"]),
                    }
                )
                if label == "all":
                    overall.update(total)
                    if kind != "separate":
                        connected.update(total)

        def totals(mode, arm=arm):
            return {
                key: sum(r[arm][mode][i] for r in rows if r[arm])
                for i, key in enumerate(("repair", "harm", "saved"))
            }

        cut = totals("cut")
        advice = totals("advice")
        projected = totals("projected")
        all_delta = summarize(overall)
        if any(abs(cut[k] + all_delta[k] - advice[k]) > 1e-6 for k in cut):
            raise ValueError("Nonadditive change")
        delta = summarize(connected)
        mix = {k: cut[k] + delta[k] for k in cut}
        ok = mix["saved"] >= 0.75 * projected["saved"]
        if arm == "program":
            ok &= (
                mix["harm"] <= 0.75 * projected["harm"]
                and mix["repair"] - mix["harm"]
                >= projected["repair"] - projected["harm"]
            )
        check.append(
            {
                "arm": arm,
                "switches": n,
                "n": 500,
                "repair": mix["repair"],
                "harm": mix["harm"],
                "net": mix["repair"] - mix["harm"],
                "saved_um": round(1000 * mix["saved"]),
                "pass": int(ok),
            }
        )
    return {"advice_neighbors.csv": out, "advice_feasibility.csv": check}


def run(val, adr, refs, root, published):
    base.private(root)
    arc = [(root / k, src.bind(root / k, h)) for k, h in ARCHIVES.items()]
    hashes, get, _, cases, texts, truth = base.load_sources(val, adr, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "refs": digest(refs),
        "sources": hashes,
        "dependencies": [digest(Path(mod.__file__)) for mod in (src, g, m, proj, base)],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Different audit")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            sig = [idx[key] for _, idx in arc]
            grade, blind = [base.archive(p, idx, i) for p, idx in arc]
            draw, history, original = get(i)
            ref = truth[i - 1]
            if blind["input"] != original["draw8"] or any(
                cases[i - 1][k] != ref[k] for k in ("design_id", "garment_id", "images")
            ):
                raise ValueError("Wrong inputs")
            row = {"rank": i, "input": sig}
            for arm in src.ARMS:
                v = grade[arm]
                if v is None:
                    row[arm] = None
                    continue
                extra = v["choice"]["advice"] - v["choice"]["cut"]
                records = (
                    details(
                        texts[arm][i - 1],
                        arm,
                        draw["drawings"][arm],
                        base.reference(ref),
                        history["proof"][arm]["initial"],
                        blind["arms"][arm],
                        v,
                    )
                    if extra
                    else []
                )
                row[arm] = {
                    "extra": extra,
                    "records": records,
                    **{
                        k: g.vector(v, k)[[10, 11, 13]].tolist()
                        for k in ("cut", "advice", "projected")
                    },
                }
            rows.append(row)
        src.writer.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
