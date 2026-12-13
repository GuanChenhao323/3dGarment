"""Separate shared edit membership from numerical transfer on frozen design edits."""

import argparse
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from probe_gather_sources import changes
from score_gather_sources import predict
from seam_fragments import signature


def transfer(x, a, b, rule):
    if rule == "copy":
        return b
    if rule == "add":
        return x + (b - a)
    if rule == "scale":
        return x * (b / a)
    raise ValueError("Unknown transfer")


def test_update(old, new, k, j, g, rule, tol):
    a = old[j][k]
    b = new[j][k]
    raw = []
    frozen = []
    for i, (x, y) in enumerate(zip(old, new, strict=True)):
        v = transfer(x[k], a, b, rule) if i in g else x[k]
        if v <= 0:
            raise ValueError("Nonpositive ratio")
        raw.append(abs(v - y[k]))
        frozen.append(
            max(x["receiver"] * abs(v - y[k]), x["donor"] * abs(1 / v - 1 / y[k]))
        )
    return {
        "exact": int(max(raw) <= tol),
        "within": int(max(frozen) <= 3),
        "fail_edges": sum(err > 3 for err in frozen),
        "error_um": round(1000 * sum(frozen)),
        "max_um": round(1000 * max(frozen)),
    }


def trace(case, neighbor):
    out = []
    for i, e in enumerate(case["probe"]["edits"]):
        if e["status"] != "ok":
            continue
        old = case["probe"]["before"]
        new = e["observed"]
        diff = changes(case, e)
        for p, (tag, k, tol) in enumerate(
            (("label", "ratio", 1e-6), ("material", "physical", 1e-5))
        ):
            for j, z in enumerate(diff):
                if not z[p]:
                    continue
                groups = predict(case["rows"], neighbor, j, e["path"])
                for m in ("solo", "value", "lineage"):
                    for rule in ("copy",) if m == "solo" else ("copy", "add", "scale"):
                        res = test_update(old, new, k, j, groups[m], rule, tol)
                        out.append(
                            {
                                "edit": i,
                                "seed": j,
                                "subset": tag,
                                "method": m,
                                "rule": rule,
                                **res,
                            }
                        )
    return out


def report(rows):
    table = {}
    for row in rows:
        for v in row["records"]:
            key = v["subset"], v["method"], v["rule"]
            c, edits, bad = table.setdefault(key, (Counter(), set(), set()))
            edit = (row["rank"], v["edit"])
            edits.add(edit)
            if not v["exact"]:
                bad.add(edit)
            c["seeds"] += 1
            for name in ("exact", "within", "fail_edges", "error_um"):
                c[name] += v[name]
            c["max_um"] = max(c["max_um"], v["max_um"])
    return {
        "transfer.csv": [
            {
                "n": len(rows),
                "subset": s,
                "method": m,
                "rule": r,
                "edits": len(e),
                "all_exact": len(e - b),
                **c,
            }
            for (s, m, r), (c, e, b) in table.items()
        ]
    }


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
                **signature(
                    ("probe_gather_sources", "pool_gather_laws", "score_gather_sources")
                ),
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
