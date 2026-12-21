"""Independent integer top-k replay and comparison to sealed named graphs."""

import argparse
from pathlib import Path
from time import process_time

from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import rank_port_graphs as search

menus = search.menus
base = menus.base
model = menus.model
STUDY = model.STUDY + "/certified"
FIRST = "759565ccc89a89733ebbada7727b8afe6b7a472fc596aa8ea9ada19060931877"
SPEC = Path("docs/port-certificates.md")


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "engine": digest(Path(search.__file__)),
        "spec": digest(SPEC),
        "prior": menus.protocol(features, paired),
        "first": FIRST,
    }


def graph(plan):
    counts = {p: [] for p in plan["slots"]}
    for (p, _), (q, _), _ in plan["stitches"]:
        counts[p].append(q)
        counts[q].append(p)
    return tuple(sorted((p, tuple(sorted(q))) for p, q in counts.items()))


def compare(a, b):
    x, y = a["plans"], b["plans"]
    same = len(x) == len(y) == 4 and not a["stop"] and not b["stop"]
    pairs = list(zip(x, y, strict=False))
    gap = max(
        (abs(round(k["score"] * 1e8) - round(v["score"] * 1e8)) for k, v in pairs),
        default=0,
    )
    return {
        "certified": int(not a["stop"] and len(x) == 4),
        "prior_complete": int(not b["stop"] and len(y) == 4),
        "exact8": int(same and gap == 0),
        "tol": int(same and gap <= 1000),
        "graphs": int(
            same and all(graph(k["plan"]) == graph(v["plan"]) for k, v in pairs)
        ),
        "plans": int(same and all(k["plan"] == v["plan"] for k, v in pairs)),
        "max_gap_1e8": gap,
        "nodes": a["nodes"],
    }


def audit(features, root, paired, part, published=False):
    out = root / STUDY
    src = root / menus.STUDY
    if read(out / "protocol.json") != protocol(features, paired) or read(
        src / "protocol.json"
    ) != menus.protocol(features, paired):
        raise ValueError("Protocol drift")
    if digest(src / "first/done.json") != FIRST:
        raise ValueError("Pilot drift")
    ids = PILOT if part == "first" else range(1, 501)
    archives = []
    for folder in (out, src):
        base.check(folder, part)
        files = read(folder / part / "done.json")["files"]
        if set(files) != {f"case_{i:03d}.json" for i in ids}:
            raise ValueError("Wrong denominator")
        if part == "all":
            base.check(folder, "first")
            if any(
                files[k] != v
                for k, v in read(folder / "first/done.json")["files"].items()
            ):
                raise ValueError("Pilot changed")
        archives.append((folder, files))
    rows = []
    for i in ids:
        a, b = [checked(*v, i) for v in archives]
        if a["input"] != b["input"]:
            raise ValueError("Layout mismatch")
        rows.append({m: compare(a["menus"][m], b["menus"][m]) for m in model.ARMS})
    table = []
    for m in model.ARMS:
        v = [r[m] for r in rows]
        t = {k: (max if k == "max_gap_1e8" else sum)(r[k] for r in v) for k in v[0]}
        table.append(
            {"method": m, "n": len(ids), **t, "max_nodes": max(r["nodes"] for r in v)}
        )
    print(table, flush=True)
    name = f"port_certificates_{part}.csv"
    if published and render(table) != Path("reports", name).read_bytes():
        raise ValueError("Changed published table")
    report = out / part / name
    if not published and not report.exists():
        with report.open("xb") as target:
            target.write(render(table))
    if report.read_bytes() != render(table):
        raise ValueError("Stored report mismatch")
    record = {
        "reports": digest(report),
        "archives": [digest(f / part / "done.json") for f, _ in archives],
        "rows": rows,
    }
    verify = out / part / "comparisons.json"
    if not published:
        record_json(verify, record)
    if read(verify) != record:
        raise ValueError("Comparison drift")
    print("audit", part, digest(verify), flush=True)
    return table


def solve(opts, x, factors, y, bank, typed):
    ranked, n, stop = search.search(factors, x, y)
    plans = []
    for score, ids in ranked:
        plan = model.assemble([opts[j] for j in ids], bank, typed)
        panels, _ = model.extract(menus.drawing.skeleton(plan))
        recovered = sorted(
            (p, v if typed else model.untyped(v)) for p, v in panels.items()
        )
        if recovered != [opts[j] for j in ids]:
            raise ValueError("Assignment roundtrip failed")
        plans.append(
            {"integer": score, "score": round(float(x[ids].sum()), 8), "plan": plan}
        )
    if len({graph(v["plan"]) for v in plans}) != len(plans):
        raise ValueError("Duplicate graph")
    return {"nodes": n, "stop": int(stop), "plans": plans}


def run(features, root, paired, tower, cells, first, published, check):
    private(root)
    part = "first" if first else "all"
    if check:
        audit(features, root, paired, part, published)
        return
    src = menus.drawing.sources(features, root, paired)
    if digest(src[0] / "all/done.json") != menus.LAYOUT:
        raise ValueError("Source drift")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if first and not published:
        bank, models = model.fit(features, paired, tower, cells, 128)
        for m, (opts, x, _) in models.items():
            factors = search.factorize(opts)
            y = search.prices(x[:1], factors)
            if not solve(opts, x[0], factors, y[0], bank, m == "typed")["plans"]:
                raise ValueError("Empty smoke")
        record_json(out / "protocol.json", stamp)
    elif read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    if not first:
        prior = audit(features, root, paired, "first")
        if any(v["tol"] != len(PILOT) for v in prior):
            raise ValueError("Inspect pilot")
    if published:
        base.check(out, part)
    ids = PILOT if first else range(1, 501)
    bank, models = model.fit(features, paired, tower, cells, 10000)
    files = {}
    start = process_time()
    compiled = {}
    for m, (opts, x, _) in models.items():
        f = search.factorize(opts)
        compiled[m] = (opts, x, f, search.prices(x[[i - 1 for i in ids]], f))
    for t, i in enumerate(ids):
        f = out / f"case_{i:03d}.json"
        obj = {
            "rank": i,
            "input": src[1][f.name],
            "source": digest(out / "protocol.json"),
            "menus": {
                m: solve(opts, x[i - 1], factors, y[t], bank, m == "typed")
                for m, (opts, x, factors, y) in compiled.items()
            },
        }
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Changed prediction")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        if first or i % 50 == 0:
            print(
                i,
                [r["nodes"] for r in obj["menus"].values()],
                round(process_time() - start, 2),
                flush=True,
            )
    if not published:
        finish(out, part, files)
    print(part, digest(out / part / "done.json"), flush=True)
    if first:
        audit(features, root, paired, "first", published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(key, type=Path)
    for label in ("first", "published", "check"):
        p.add_argument("--" + label, action="store_true")
    run(**vars(p.parse_args()))
