"""Grade isolated gather amount changes on the same ordered Geometry outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, match, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_cycle_options import OLD
from ordered_drawings import STAGES, relative
from paired8_transfer import load_sources
from paired_program_peers import archive
from predict_cycle_residuals import CROSS, MODES, PLAN, READERS
from predict_stitch_program import digest
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

PRED = "6b48ca2d9b9ef73d522ef543e1459f93c0c92defc51b0bd5b094cfebc7b14440"
ARC = "931d208ee7b2485ebc69c6864a059f252c717b1d65cf9da81e2748215f77dc43"


def grade(data, options, old, original, goals):
    first = [0 if v == 0 else (v[0], v[1], v[2][0]) for v in options]
    if first != relative(data, original):
        raise ValueError("Original address decision changed")
    for v in options:
        if v and (
            len(v[2]) != len(MODES)
            or not all(np.isfinite(v[2]))
            or (v[0] == "ease" and len(set(v[2])) != 1)
        ):
            raise ValueError("Bad option")
    result = {}
    for j, k in enumerate(MODES):
        ops = [0 if not v else [v[0], v[1], v[2][j]] for v in options]
        src = annotated(data, ops=ops)
        levels = []
        for name, s in (("sewn", True), ("exact", False)):
            code = match(rings(src, s), goals[s])
            if any(
                (code >= t) != old[name + "_" + f]
                for t, f in enumerate(STAGES, 1)
                if t < 4 or not j
            ):
                raise ValueError("Original verdict or roles changed")
            levels.append(int(code == 4))
        if levels[1] > levels[0]:
            raise ValueError("Inconsistent assignment")
        result[k] = levels
    return result


def gate(idx):
    a = idx["overall", "shape", "tail"]
    b = idx["overall", "shape", "contour"]
    c = idx["overall", "procedure", "tail"]
    d = a["sewn"] - b["sewn"]
    e = a["sewn"] - c["sewn"]
    f = a["exact"] - max(b["exact"], c["exact"])
    g = (
        idx["nonmodal", "shape", "tail"]["sewn"]
        - idx["nonmodal", "shape", "contour"]["sewn"]
    )
    return {
        "vs_self": d,
        "vs_procedure": e,
        "boundary": f,
        "nonmodal": g,
        "advance": int(d >= 5 and min(e, f) >= 0 and g > 0),
    }


def tables(rows):
    counts = []
    effects = []
    rng = np.random.default_rng(1212)
    for sub, n in [("overall", 500), ("nonmodal", 303), ("other", 197)]:
        g = [
            r for r in rows if sub == "overall" or r["nonmodal"] == (sub == "nonmodal")
        ]
        if len(g) != n:
            raise ValueError("Wrong subset")
        w = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
        vals = {}
        for m in READERS:
            for k in MODES:
                a = np.array([r[m][k] for r in g])
                vals[m, k] = a
                counts.append(
                    {
                        "subset": sub,
                        "reader": m,
                        "mode": k,
                        "n": n,
                        "valid": sum(r["valid"] for r in g),
                        "sewn": int(a[:, 0].sum()),
                        "exact": int(a[:, 1].sum()),
                    }
                )
        for (m, k), v in vals.items():
            if k == "contour":
                continue
            controls = [(m, "contour")]
            if m == "shape" and k == "tail":
                controls.append(("procedure", "tail"))
            for a, b in controls:
                d = v - vals[a, b]
                lo, hi = np.percentile(w @ d, [2.5, 97.5], axis=0)
                for j, f in enumerate(("sewn", "exact")):
                    x = d[:, j]
                    effects.append(
                        {
                            "subset": sub,
                            "reader": m,
                            "mode": k,
                            "control": a + "_" + b,
                            "metric": f,
                            "gain": int(sum(x > 0)),
                            "loss": int(sum(x < 0)),
                            "delta": int(x.sum()),
                            "lo": round(float(lo[j]), 3),
                            "hi": round(float(hi[j]), 3),
                        }
                    )
    idx = {(r["subset"], r["reader"], r["mode"]): r for r in counts}
    return {
        "resweight_scores.csv": counts,
        "resweight_pairs.csv": effects,
        "resweight_gate.csv": [gate(idx)],
    }


def run(val, adr, refs, root, first, published):
    hashes, source, _, _, texts, truth = load_sources(val, adr, refs)
    out = root / "resweight_scores"
    sources = (
        ("cycle_residuals", "predict_cycle_residuals", PRED),
        ("cycle_amounts", "predict_cycle_amounts", CROSS),
        ("cross_scores", "grade_cycle_amounts", OLD),
        ("arc_inputs", "diagnose_cycle_arcs", ARC),
    )
    indexes = []
    for folder, script, seal in sources:
        meta, idx = inputs(root / folder, "all", script)
        if digest(root / folder / "all/done.json") != seal:
            raise ValueError("Unexpected cohort")
        indexes.append(idx)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "inputs": [s[2] for s in sources],
        "refs": digest(refs),
        "drawings": hashes,
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "diagnose_cycle_arcs",
                    "predict_cycle_residuals",
                    "grade_cycle_options",
                    "grade_cycle_amounts",
                )
            ),
        },
    }

    def sig(name):
        return [f[name] for f in indexes]

    if published:
        record, index = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, index, i) for i in range(1, 501)]
        if record != stamp or any(
            r["input"] != sig(f"case_{i:03d}.json") for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Archive mismatch")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced residual predictions")
        return

    def one(i, name):
        p, c, h, t = [
            checked(root / k[0], f, i) for k, f in zip(sources, indexes, strict=True)
        ]
        r = truth[i - 1]
        valid = p["options"] is not None
        if (
            p["design"] != r["design_id"]
            or p["input"] != indexes[1][name]
            or p["input"] != h["input"][0]
            or source(i)[2]["draw8"] != c["input"][0]
            or valid != (c["geometry"] is not None)
        ):
            raise ValueError("Mismatched inputs")
        truth_graph = annotated(
            structure(json.loads(r["geometry_text"])), truth=expected(*reference(r))
        )
        goals = {s: rings(truth_graph, s) for s in (True, False)}
        result = {}
        for m in READERS:
            old = h["scores"]["geometry"][m + "_contour"]
            if old["valid"] != valid:
                raise ValueError("Different rejection")
            result[m] = (
                grade(
                    structure(json.loads(texts["geometry"][i - 1])),
                    p["options"][m],
                    old,
                    c["geometry"][m]["contour"],
                    goals,
                )
                if valid
                else {k: [0, 0] for k in MODES}
            )
            if result[m]["direct"][0] != (t[m]["any"][4] if t[m] else 0):
                raise ValueError("Direct ratio changed")
        return {"input": sig(name), "valid": valid, "nonmodal": t["nonmodal"], **result}

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
