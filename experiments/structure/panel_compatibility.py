"""Test whether selecting one training outline per panel can satisfy every join."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from experiments.structure import evaluate_walk as base
from experiments.structure import panel_library as bank
from experiments.structure import seam_domains as csp
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/panel-library-compatibility.md")
SEAL = "f0f1d09e0cc033558ebbfdfec2eb8b2d5985f6a8d7757d31f34a67ee70a1049b"
ARMS = ("declared", "predicted")
MODES = ("short", "extended")
LEVELS = ("local", "block", "joint")


def candidates(obj, row, library):
    flags = bank.masks(obj)
    pool = {}
    ids = {}
    for p, v in zip(obj["panels"], row["picks"], strict=True):
        k = p["name"]
        items = []
        for i, t, j in v["ids"]:
            a, mask = library[i, t]
            if bank.shift(mask, j) != flags[k]:
                raise ValueError("Incompatible slot")
            items.append(bank.graft(p, ((i, t, j), a)))
        if not items:
            items = [p]
        ids[k] = v["ids"].index(v["chosen"]["restricted"]) if v["ids"] else 0
        pool[k] = [*items, p]
    return pool, ids


def lengths(p):
    return [float(curve(p, i).length()) for i in range(len(p["edges"]))]


def verify(obj, pool, picks, ops):
    draw = {**obj, "panels": [pool[k][picks[k]] for k in pool]}
    p = parse_output(compact(draw), "geometry")[0]
    return max(float(residual(p, op)) for op in ops)


def analyze(obj, w, row, library):
    pool, restricted = candidates(obj, row, library)
    all_lengths = {
        k: np.array([lengths(p) for p in options]) for k, options in pool.items()
    }
    results = {}
    for arm in ARMS:
        ops = expand(obj, w["rules"][arm])
        tables, _ = csp.factors(all_lengths, ops)
        original = {k: len(v) - 1 for k, v in pool.items()}
        source = csp.maximum(tables, original)
        if arm == "declared":
            for method, idx in (
                ("predicted", original),
                ("nearest", dict.fromkeys(pool, 0)),
                ("restricted", restricted),
            ):
                bad = 0
                for op in ops:
                    t, _ = csp.factors(all_lengths, [op])
                    bad += int(csp.maximum(t, idx) > 3)
                if bad != row["scores"][method]["supplied_over"]:
                    raise ValueError("Different decoded length")
        out = {"start": source}
        for mode in MODES:
            x = (
                all_lengths
                if mode == "extended"
                else {k: v[:-1] for k, v in all_lengths.items()}
            )
            best = csp.optimize(x, ops)
            exact = verify(obj, pool, best["picks"], ops)
            if abs(exact - best["joint"]) > 1e-6 or (exact > 3) != (best["joint"] > 3):
                raise ValueError("Independent residual changed")
            out[mode] = best
        if (
            any(out["short"][k] < out["extended"][k] for k in (*LEVELS, "impossible"))
            or out["extended"]["joint"] > source
        ):
            raise ValueError("Feasibility lost after enlargement")
        results[arm] = out
    return results


def tables(rows):
    summary = []
    gate = []
    for flag, tag in ((True, "novel"), (False, "familiar")):
        for arm in ARMS:
            group = [r["result"][arm] for r in rows if r["novel"] == flag]
            if len(group) != 42:
                raise ValueError("Wrong cohort")
            for mode in MODES:
                stats = [r[mode] for r in group]
                hits = {k: sum(s[k] <= 3 for s in stats) for k in LEVELS}
                rec = {
                    "support": tag,
                    "arm": arm,
                    "bank": mode,
                    "n": len(stats),
                    "seams": sum(s["stitches"] for s in stats),
                    "impossible": sum(s["impossible"] for s in stats),
                    "start": sum(r["start"] <= 3 for r in group),
                    **hits,
                    "fail_local": 42 - hits["local"],
                    "fail_block": hits["local"] - hits["block"],
                    "fail_joint": hits["block"] - hits["joint"],
                }
                for k in ("start", *LEVELS):
                    vals = [s[k] for s in (group if k == "start" else stats)]
                    rec[k + "_median_um"] = round(1000 * np.median(vals))
                    rec[k + "_p90_um"] = round(1000 * np.quantile(vals, 0.9))
                summary.append(rec)
                if flag and arm == "declared" and mode == "extended":
                    gate.append({"continuous": int(hits["joint"] < 21)})
    return {"panelcompat_counts.csv": summary, "panelcompat_gate.csv": gate}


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
    stamp = {
        "code": digest(Path(__file__)),
        "solver": digest(Path(csp.__file__)),
        "spec": digest(SPEC),
        "archive": SEAL,
        "helpers": signature(
            (
                "probe_mate_length",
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
    out = root / "panel_compatibility"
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
        result = analyze(obj, w, r, library)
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
