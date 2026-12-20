"""Attribute paired changes by named structure and local training support."""

import argparse
import json
from pathlib import Path

from audit_bundle_counts import vocabulary
from audit_realized_graphs import named
from boundary_bundles import encode
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import evaluate_walk as base
from experiments.structure import execute_neighbors as source
from experiments.structure import transfer_neighbors as study
from sewable.gen.stitch_program import compact

STUDY = "neighbor_choices"
SPEC = Path("docs/neighbor-choices.md")
GEN = "1e8a728231e7aa60bea57ae7687b80c12dafb26e8bd425c22b57ad2d09c27eba"
GRADE = "210b722427bf6abcd7ef8dc1af46a700d0dafc6bde9b07139873b02e83f05079"


def commands(graph, ops):
    out = {}
    for (a, b, f), op in zip(graph[1], ops, strict=True):
        t = ("equal", None, None) if op == 0 else (op[0], (a, b)[op[1]], op[2])
        out[min(a, b), max(a, b), f] = t
    if len(out) != len(ops):
        raise ValueError("Duplicate address")
    return out


def compare(p, q, sa, sb, domain):
    g, h = named(p), named(q)
    old, new = commands(g, p["operations"]), commands(h, q["operations"])
    common = old.keys() & new.keys()
    kind = side = amount = 0
    for k in common:
        if old[k][0] != new[k][0]:
            kind += 1
        elif old[k][1] != new[k][1]:
            side += 1
        elif old[k][2] != new[k][2]:
            amount += 1
    stratum = (
        "different" if old.keys() != new.keys() else "same" if g[0] == h[0] else "size"
    )
    catalog = encode(
        {
            "panels": [{"name": k, "edges": range(n)} for k, n in sorted(h[0].items())],
            "stitches": h[1],
        }
    )
    mask = int(any(len(k) == 1 and v not in domain[k] for k, v in catalog.items()))
    group = int(any(len(k) == 2 and v not in domain[k] for k, v in catalog.items()))
    if stratum != "different" and (
        sa["oriented"] != sb["oriented"] or (old == new and sa["full"] != sb["full"])
    ):
        raise ValueError("Same seam instructions changed score")
    out = {
        "shared": len(common),
        "kind_changes": kind,
        "side_changes": side,
        "value_changes": amount,
        "mask": mask,
        "bundle": group,
        "changed": int(kind + side + amount > 0),
        "new_order_full": int(sb["oriented"] > sa["oriented"] and sb["full"]),
    }
    for k in ("oriented", "exact", "direction", "full"):
        out[k] = sb[k]
        out[k + "_gain"] = int(sb[k] > sa[k])
        out[k + "_loss"] = int(sb[k] < sa[k])
    return {
        "structure": stratum,
        "support": "new" if mask or group else "known",
        "metrics": out,
    }


def rows(root, ids):
    meta = source.draw.atom.original(root, "all")
    domain = dict(zip(*vocabulary(meta), strict=True))
    paths = [
        root / x / y
        for x, y in (
            (source.draw.STUDY, "execute"),
            (source.STUDY, "execute"),
            (source.STUDY, "grade"),
            (study.STUDY, "execute"),
            (study.STUDY, "grade"),
        )
    ]
    files = [
        source.check(path, h)
        for path, h in zip(
            paths, (source.PREV, study.BLIND, study.GRADE, GEN, GRADE), strict=True
        )
    ]
    for i in ids:
        first, old, oldgrade, new, grade = [
            checked(path, f, i) for path, f in zip(paths, files, strict=True)
        ]
        if (
            not first["input"] == old["input"] == new["input"]
            or grade["input"] != files[3][f"case_{i:03d}.json"]
            or oldgrade["input"]["execute"] != files[1][f"case_{i:03d}.json"]
        ):
            raise ValueError("Unpaired archives")
        result = {}
        for name, m, row, scores in (
            ("initial", "predicted", old, oldgrade["scores"]["image"]),
            ("transfer", "coupled", new, grade["scores"]),
        ):
            result[name] = compare(
                first["plans"][m],
                row["plans"]["neighbor"],
                scores[m],
                scores["neighbor"],
                domain,
            )
        yield {
            "rank": i,
            "input": files[4][f"case_{i:03d}.json"],
            "novel": grade["novel"],
            "unseen": grade["unseen"],
            **result,
        }


def tables(result):
    data = []
    for tag, n in SUPPORT.items():
        sub = [r for r in result if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Lost designs")
        for model in ("initial", "transfer"):
            for field, options in (
                ("structure", ("same", "size", "different")),
                ("support", ("known", "new")),
            ):
                for option in options:
                    vs = [r[model]["metrics"] for r in sub if r[model][field] == option]
                    data.append(
                        {
                            "support": tag,
                            "method": model,
                            "group": option,
                            "n": len(vs),
                            **{
                                k: sum(v[k] for v in vs)
                                for k in sorted(sub[0][model]["metrics"])
                            },
                        }
                    )
    return {"neighbor_choices.csv": data}


def run(root, first, published):
    private(root)
    if first and published:
        raise ValueError("Full replay required")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "previous": digest(Path(study.__file__)),
        "source": digest(Path(source.__file__)),
        "transfer": GRADE,
        "baseline": study.GRADE,
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(root, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
