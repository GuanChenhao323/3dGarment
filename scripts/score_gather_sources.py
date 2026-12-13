"""Replay edits from a single revealed gather on supplied references."""

import argparse
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from probe_gather_sources import changes
from seam_fragments import signature

METHODS = ("solo", "neighbor", "call", "value", "section", "lineage", "parameter")


def predict(rows, neighbor, seed, path):
    n = len(rows)
    if sorted(j for g in neighbor for j in g) != list(range(n)):
        raise ValueError("Missing neighbor")
    v = rows[seed]
    call = {j for j, r in enumerate(rows) if r["call"] == v["call"]}
    value = {
        j for j, r in enumerate(rows) if round(r["ratio"], 6) == round(v["ratio"], 6)
    }
    return {
        "solo": {seed},
        "neighbor": next(set(g) for g in neighbor if seed in g),
        "call": call,
        "value": value,
        "section": call & value,
        "lineage": {seed}
        | {j for j, r in enumerate(rows) if set(v["params"]) & set(r["params"])},
        "parameter": {seed} | {j for j, r in enumerate(rows) if path in r["params"]},
    }


def trace(case, neighbor):
    records = []
    for i, e in enumerate(case["probe"]["edits"]):
        if e["status"] != "ok":
            continue
        diff = changes(case, e)
        actual = [x["ratio"] for x in e["observed"]]
        old = [x["ratio"] for x in case["probe"]["before"]]
        for k, endpoint in enumerate(("label", "material")):
            response = {j for j, z in enumerate(diff) if z[k]}
            for seed in sorted(response):
                for m, g in predict(case["rows"], neighbor, seed, e["path"]).items():
                    r = {
                        "edit": i,
                        "seed": seed,
                        "method": m,
                        "subset": endpoint,
                        "peers": len(response) - 1,
                        "predicted": len(g) - 1,
                        "tp": len(response & g) - 1,
                        "miss": len(response - g),
                        "extra": len(g - response),
                        "exact": int(g == response),
                    }
                    if k == 0:
                        proposed = [
                            actual[seed] if j in g else x for j, x in enumerate(old)
                        ]
                        r["replay"] = int(
                            all(
                                abs(x - y) <= 1e-6
                                for x, y in zip(proposed, actual, strict=True)
                            )
                        )
                    records.append(r)
    return records


def report(rows):
    tables = {}
    for k in ("label", "material"):
        buf = []
        for m in METHODS:
            g = [
                (r["rank"], v)
                for r in rows
                for v in r["records"]
                if v["method"] == m and v["subset"] == k
            ]
            edits = Counter((i, v["edit"]) for i, v in g)
            totals = Counter()
            for _, v in g:
                totals.update(
                    {
                        key: x
                        for key, x in v.items()
                        if key not in ("edit", "seed", "method", "subset")
                    }
                )
            buf.append(
                {
                    "n": len(rows),
                    "method": m,
                    "designs": len({i for i, v in g}),
                    "edits": len(edits),
                    "multi": sum(n > 1 for n in edits.values()),
                    "seeds": len(g),
                    **totals,
                    "all_seeds_exact": len(edits)
                    - len({(i, v["edit"]) for i, v in g if not v["exact"]}),
                }
            )
        tables[k + ".csv"] = buf
    return tables


def run(src, pool, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    sm, sf = inputs(src, "all", "probe_gather_sources")
    pm, pf = inputs(pool, "all", "pool_gather_laws")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **sm["helpers"],
                **pm["helpers"],
                **signature(("probe_gather_sources", "pool_gather_laws")),
            },
            "src": digest(src / "all/done.json"),
            "pool": digest(pool / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i in range(1, 501):
        f = out / f"case_{i:03d}.json"
        if (f.name in sf) != (f.name in pf):
            raise ValueError("Different split")
        if f.name not in sf:
            continue
        case = checked(src, sf, i)
        peer = checked(pool, pf, i)
        if case["archive"] != peer["archive"] or case["input"] != peer["input"]:
            raise ValueError("Stale source")
        entry = {
            "source": stamp,
            "rank": i,
            "input": sf[f.name],
            "pool": pf[f.name],
            "records": trace(case, peer["groups"]["neighbor"]),
        }
        record_json(f, entry)
        files[f.name] = digest(f)
        rows.append(entry)
        if first and len(rows) == 8:
            break
    if len(rows) != (8 if first else 111):
        raise ValueError("Missing cases")
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("src", "pool", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
