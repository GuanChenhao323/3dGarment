"""Evaluate the same gather edit on all eligible 8B Emitted parents."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from guard_cut_geometry import failures
from paired8_precision import SOURCE
from paired8_transfer import (
    convert,
    displacement,
    flags,
    load_sources,
    private,
    residual,
    survivors,
)
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from solve_local_seam_graph import solve_local

from sewable.gen.stitch_program import compact

ARMS = ("parent", "repeat", "measured", "emitted")


def select(src, f):
    targets = []
    gains = []
    for i in range(1, 501):
        v = checked(src, f, i)["outputs"]
        p = v.get("program_emitted")
        if flags(p)["retained_joint"] and "gather" in p["types"]:
            targets.append(i)
            if "program_procedure" not in v:
                gains.append(i)
    if len(targets) != 14 or len(gains) != 2:
        raise ValueError("Selection drift")
    return targets, gains[0]


def requests(p, ops):
    j = next(i for i, o in enumerate(ops) if o[0] == "gather")
    a, b = (p.edge(tuple(t)).length() for t in ops[j][1:3])
    records = {"parent": ops, "repeat": ops}
    for k, x in (("measured", a / b), ("emitted", ops[j][3])):
        r = ops.copy()
        r[j] = [*ops[j][:3], x * 1.05]
        records[k] = r
    return j, records


def updated(ops, truth, j):
    if [pair(*o[1:3]) for o in ops] != [pair(*o[1:3]) for o in truth] or compact(
        ops[j][:3]
    ) != compact(truth[j][:3]):
        raise ValueError("Incorrect operand or ordering")
    t = truth.copy()
    t[j] = [*truth[j][:3], truth[j][3] * 1.05]
    return t


def context(val, adr, refs, root):
    private(root)
    src = root / "paired8_transfer"
    m, f = inputs(src, "all", "paired8_transfer")
    hashes, get, raw, cases, texts, truth = load_sources(val, adr, refs)
    if not (
        digest(src / "all/done.json") == SOURCE
        and hashes == m["sources"]
        and all(
            digest(Path("sewable") / (k + ".py")) == v for k, v in m["modules"].items()
        )
    ):
        raise ValueError("Stale input")
    targets, chosen = select(src, f)

    def prepare(i):
        d, g, sig = get(i)
        prev = checked(src, f, i)
        if sig != prev["input"]:
            raise ValueError("Mismatched case")
        shape = survivors(i, d, g, raw, cases[i - 1], texts, truth[i - 1])[
            "program_emitted"
        ]
        p, ops, t, joint = shape
        if not joint or any(residual(p, o) > 3 for o in t + ops):
            raise ValueError("No joint parent")
        j, rules = requests(p, ops)
        return p, j, rules, updated(ops, t, j), d, texts["program"][i - 1], truth[i - 1]

    return m, f, targets, chosen, prepare


def outcome(p, q, j, ops, t, folder):
    motion = displacement(p, q)
    if motion > 10.00001 or [pair(s.a, s.b) for s in p.stitches] != [
        pair(s.a, s.b) for s in q.stitches
    ]:
        raise ValueError("Changed addresses or exceeded edit budget")
    vals = [residual(q, o) for o in t]
    bad = [i for i, x in enumerate(vals) if x > 3]
    conversions = {s: convert(folder, q, ops, t, s) for s in ("mesh", "dxf")}
    ok = {k: int(v["structural"] and not v["bad"]) for k, v in conversions.items()}
    cut = int(bool(failures(q)))
    analytic = int(not cut and not bad)
    own = int(all(residual(q, o) <= 3 for o in ops))
    record = {
        "moved": int(motion > 1e-7),
        "target": int(j not in bad),
        "harm": int(any(k != j for k in bad)),
        "cut": cut,
        "own": own,
        "analytic": analytic,
        **ok,
        "retained": analytic * ok["dxf"] * ok["mesh"],
        "own_all": int(
            own
            and all(v["structural"] and not v["own_bad"] for v in conversions.values())
        ),
        "target_um": round(vals[j] * 1000),
        "motion_um": round(motion * 1000),
    }
    return {
        "values": record,
        "coordinates": {k: v.vertices.tolist() for k, v in q.panels.items()},
        "rules": ops,
        "residuals": vals,
        "conversion": conversions,
    }


def one(i, prepare, folder):
    p, j, rules, t, *_ = prepare(i)
    results = {}
    for k, ops in rules.items():
        try:
            q = p if k == "parent" else solve_local(p, ops)
        except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            results[k] = {"failure": type(exc).__name__}
            continue
        results[k] = outcome(p, q, j, ops, t, folder)
    return {
        "parent": i,
        "target": j,
        "truth": t,
        "methods": results,
        "needed": int(residual(p, t[j]) > 3),
    }


def tables(rows):
    scores = []
    pairs = []
    if len(rows) != 14:
        raise ValueError("Lost records")
    fields = rows[0]["methods"]["parent"]["values"]
    for tag, part in (("eligible", rows), ("needed", [r for r in rows if r["needed"]])):

        def at(r, k):
            return r["methods"][k].get("values", {})

        for k in ARMS:
            v = [at(r, k) for r in part]
            z = {m: sum(u.get(m, 0) for u in v) for m in fields}
            peak = max((x.get("motion_um", 0) for x in v), default=0)
            scores.append(
                {
                    "support": tag,
                    "arm": k,
                    "scheduled": 500,
                    "n": len(part),
                    "failed": sum(not x for x in v),
                    **z,
                    "max_motion_um": peak,
                }
            )
        for b in ARMS[:-1]:
            for m in ("target", "analytic", "retained"):
                a = [(at(r, "emitted").get(m, 0), at(r, b).get(m, 0)) for r in part]
                pairs.append(
                    {
                        "support": tag,
                        "vs": b,
                        "metric": m,
                        "both": a.count((1, 1)),
                        "gain": a.count((1, 0)),
                        "loss": a.count((0, 1)),
                        "neither": a.count((0, 0)),
                    }
                )
    return {"transfer_edit_scores.csv": scores, "transfer_edit_pairs.csv": pairs}


def run(val, adr, refs, root, first, published):
    m, f, targets, chosen, prepare = context(val, adr, refs, root)
    out = root / "paired8_edit_json"
    out.mkdir(exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "paired8_transfer",
                    "paired8_precision",
                    "guard_cut_geometry",
                    "compare_visible_repairs",
                    "solve_local_seam_graph",
                )
            ),
        },
        "source": SOURCE,
        "plan": digest(Path("docs/paired8-edit.md")),
        "assembly": chosen,
        "selected": targets,
    }
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        data = tables([checked(out, idx, j) for j in range(1, 15)])
        if prev != meta or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed published edit results")
        print("Reproduced 8B edit summaries")
        return
    record_json(out / "protocol.json", meta)
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    files = {}
    rows = []
    for j, i in enumerate(targets[:1] if first else targets, 1):
        row = {
            "rank": j,
            "source": digest(out / "protocol.json"),
            "input": f[f"case_{i:03d}.json"],
            **one(i, prepare, out),
        }
        if old and j == 1 and compact(row) != compact(checked(out, old, j)):
            raise ValueError("Edit pilot drift")
        name = f"case_{j:03d}.json"
        record_json(out / name, json.loads(compact(row)))
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
