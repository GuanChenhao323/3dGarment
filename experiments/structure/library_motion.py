"""Bounds and attained fixed-control solves on the panel shortlist."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from guard_cut_geometry import failures
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from seam_reach import length_interval
from solve_local_seam_graph import residual, solve_local

from experiments.structure import evaluate_walk as base
from experiments.structure import panel_compatibility as prior
from experiments.structure import panel_library as bank
from experiments.structure import seam_domains as csp
from experiments.structure.panel_compatibility import ARMS, SEAL, candidates
from sewable.core.geometry import Arc
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/panel-library-motion.md")
ARCHIVE = "3773726d4d92703ec09f79a3adfa5d6bd548b542a944b17a1177ad3ba985f8ca"
EPS = 1e-6


def intervals(panel):
    edges = [curve(panel, i) for i in range(len(panel["edges"]))]
    n = len(edges)
    fixed = {
        j for i, e in enumerate(edges) if isinstance(e, Arc) for j in (i, (i + 1) % n)
    }
    r = [0.0 if i in fixed else 10.0 for i in range(n)]
    values = []
    for i, e in enumerate(edges):
        a, b = length_interval(e, r[i], r[(i + 1) % n])
        if not a - EPS <= e.length() <= b + EPS:
            raise ValueError("Unbounded starting length")
        values.append((a, b))
    return values


def floor(op, first, second):
    a, A = first
    b, B = second
    if op[0] == "seam_equal":
        return np.maximum(0, np.maximum(a - B, b - A))
    if op[0] == "gather":
        return np.maximum(0, np.maximum(a / op[3] - B, b - A / op[3]))
    if op[0] == "ease":
        return np.maximum(0, np.maximum(a / (1 + op[3]) - B, b - A))
    raise ValueError("Unknown command")


def relaxed(bounds, ops):
    t = {}
    missed = 0
    for op in ops:
        (i, x), (j, y) = op[1:3]
        a = bounds[i][:, x].T
        b = bounds[j][:, y].T
        if i != j:
            a, b = a[:, :, None], b[:, None, :]
        c = floor(op, a, b)
        if not np.isfinite(c).all():
            raise ValueError("Bad length interval")
        missed += int(c.min() > 3 + EPS)
        if j < i:
            i, j, c = j, i, c.T
        t[i, j] = np.maximum(t.get((i, j), 0), c)
    counts = {k: len(v) for k, v in bounds.items()}
    ids = csp.feasible(counts, t, 3 + EPS)
    if ids is not None and csp.maximum(t, ids) > 3 + EPS:
        raise ValueError("Invalid bound witness")
    return {
        "local": int(not missed),
        "block": int(all(np.min(c) <= 3 + EPS for c in t.values())),
        "possible": int(ids is not None),
        "missed": missed,
        "relaxed_picks": ids,
    }


def project(obj, pool, ids, ops, target, oldmax):
    raw = {**obj, "panels": [pool[k][ids[k]] for k in pool]}
    p = parse_output(compact(raw), "geometry")[0]
    before = np.array([residual(p, op) for op in ops])
    if abs(before.max() - oldmax) > EPS:
        raise ValueError("Changed starting witness")
    q = solve_local(p, ops)
    motion = displacement(p, q)
    if motion > 10 + EPS:
        raise ValueError("Movement budget")
    after = np.array([residual(q, op) for op in ops])
    final = np.array([residual(q, op) for op in target])
    return {
        "initial": int(before.max() <= 3),
        "solved": int(after.max() <= 3),
        "before": int(sum(before > 3)),
        "after": int(sum(after > 3)),
        "repair": int(sum((before > 3) & (after <= 3))),
        "harm": int(sum((before <= 3) & (after > 3))),
        "independent": int(final.max() <= 3),
        "independent_bad": int(sum(final > 3)),
        "peak": float(after.max()),
        "declared_peak": float(final.max()),
        "motion": float(motion),
        "cut": int(bool(failures(q))),
        "initial_cut": int(bool(failures(p))),
    }


def analyze(obj, w, row, library, archived):
    pool, _ = candidates(obj, row, library)
    bounds = {k: np.array([intervals(p) for p in v]) for k, v in pool.items()}
    result = {}
    target = expand(obj, w["rules"]["declared"])
    for arm in ARMS:
        ops = expand(obj, w["rules"][arm])
        z = archived[arm]
        orig = {k: len(v) - 1 for k, v in pool.items()}
        d = {}
        for mode in ("start", "extended"):
            opts = {k: v[-1:] for k, v in bounds.items()} if mode == "start" else bounds
            reach = relaxed(opts, ops)
            ids = orig if mode == "start" else z[mode]["picks"]
            peak = z["start"] if mode == "start" else z[mode]["joint"]
            realized = project(obj, pool, ids, ops, target, peak)
            combined = {**reach, **realized}
            if (
                not combined["initial"]
                <= combined["solved"]
                <= combined["possible"]
                <= combined["block"]
                <= combined["local"]
                or combined["before"] - combined["after"]
                != combined["repair"] - combined["harm"]
            ):
                raise ValueError("Projection contradicts bounds")
            d[mode] = combined
        if (
            d["start"]["possible"] > d["extended"]["possible"]
            or d["start"]["missed"] < d["extended"]["missed"]
        ):
            raise ValueError("Enlargement lost support")
        result[arm] = d
    for mode in ("start", "extended"):
        if (
            result["predicted"][mode]["independent"]
            > result["declared"][mode]["possible"]
        ):
            raise ValueError("Cross-score contradicts exclusion")
    return result


def tables(rows):
    totals = []
    gate = []
    for flag, tag in ((True, "novel"), (False, "familiar")):
        for arm in ARMS:
            g = [r["result"][arm] for r in rows if r["novel"] == flag]
            if len(g) != 42:
                raise ValueError("Wrong support")
            for mode in ("start", "extended"):
                z = [r[mode] for r in g]
                rec = {
                    k: sum(s[k] for s in z)
                    for k in z[0]
                    if k not in ("relaxed_picks", "motion", "peak", "declared_peak")
                }
                totals.append(
                    {
                        "support": tag,
                        "arm": arm,
                        "bank": mode,
                        "n": len(z),
                        **rec,
                        "best_of_two": sum(
                            max(r[m]["solved"] for m in ("start", mode)) for r in g
                        ),
                        "median_peak_um": round(
                            1000 * np.median([s["peak"] for s in z])
                        ),
                        "median_declared_um": round(
                            1000 * np.median([s["declared_peak"] for s in z])
                        ),
                        "max_motion_um": round(1000 * max(s["motion"] for s in z)),
                    }
                )
                if flag and arm == "declared" and mode == "extended":
                    gate.append({"upstream": int(rec["possible"] <= 21)})
    return {"panelmove_counts.csv": totals, "panelmove_gate.csv": gate}


def run(root, paired, first, published):
    private(root)
    if first and published:
        raise ValueError("Cannot replay partial report")
    path = root / "panel_library"
    base.check(path, "all")
    index = read(path / "all/done.json")["files"]
    meta = read(path / "protocol.json")
    src = root / "witness_closure"
    _, idx = inputs(src, "all", "witness_closure")
    if (
        digest(path / "all/done.json") != SEAL
        or digest(src / "all/done.json") != meta["sources"]["witness_closure"]
        or digest(paired / "geometry.train.jsonl") != meta["training"]
        or digest(Path(bank.__file__)) != meta["code"]
    ):
        raise ValueError("Input drift")
    history = root / "panel_compatibility"
    base.check(history, "all")
    if (
        digest(history / "all/done.json") != ARCHIVE
        or digest(Path(prior.__file__)) != read(history / "protocol.json")["code"]
    ):
        raise ValueError("Changed minimax archive")
    files = read(history / "all/done.json")["files"]
    stamp = {
        "prior": ARCHIVE,
        "code": digest(Path(__file__)),
        "solver": digest(Path(csp.__file__)),
        "spec": digest(SPEC),
        "archive": SEAL,
        "helpers": signature(
            (
                "probe_mate_length",
                "score_coupled_images",
                "seam_reach",
                "guard_cut_geometry",
                "repair_rectangular_panels",
                "score_stitch_program",
                "solve_local_seam_graph",
            )
        ),
        "modules": [
            digest(Path("sewable", s))
            for s in ("check/seamline.py", "gen/schema.py", "gen/stitch_program.py")
        ],
    }
    out = root / "panel_move"
    out.mkdir(exist_ok=True)
    part = "first" if first else "all"
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    pilot = read(path / "first/done.json")["files"]
    cases = [
        checked(path, index, int(k[5:-5]))
        for k in sorted(pilot if first else index)
        if k.startswith("case_")
    ]
    if len(cases) != (4 if first else 84):
        raise ValueError("Missing record")
    need = {(i, j) for r in cases for p in r["picks"] for i, j, _ in p["ids"]}
    library = {}
    for i, _, g in base.rows(paired, "geometry", 0, 10000):
        flags = bank.masks(g)
        for j, p in enumerate(g["panels"]):
            if (i, j) in need:
                library[i, j] = p, flags[p["name"]]
    if set(library) != need:
        raise ValueError("Training panel missing")
    saved = {}
    rows = []
    for j, r in enumerate(cases, 1):
        i = r["rank"]
        w = checked(src, idx, i)
        obj = w["drawings"]["predicted"]["geometry"]
        result = analyze(obj, w, r, library, checked(history, files, i)["result"])
        row = {
            "rank": i,
            "source": digest(out / "protocol.json"),
            "novel": r["novel"],
            "result": result,
        }
        f = out / f"case_{i:03d}.json"
        if published or not first and f.name in pilot:
            if read(f) != row:
                raise ValueError("Case drift")
        else:
            record_json(f, row)
        saved[f.name] = digest(f)
        rows.append(row)
        if j % 20 == 0:
            print(j, flush=True)
    summary = {} if first else tables(rows)
    if not published:
        finish(out, part, saved, summary)
    for k, v in summary.items():
        f = out / part / k
        if (
            render(v) != f.read_bytes()
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed report")
        print(k, digest(f))
    print(part, digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
