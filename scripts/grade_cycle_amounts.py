"""Evaluate crossed scalar policies with the original single-bijection tests."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, match, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_panel_inventory import SUBSETS
from ordered_drawings import FIELDS, STAGES, relative
from paired8_transfer import load_sources
from paired_program_peers import archive
from predict_cycle_amounts import METHODS, PLAN, READERS
from predict_stitch_program import digest
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

PRED = "d7d45c6224cc26932d612826881852fbb4516600cd65aa60b2651a2fbfb938ad"
OLD = "29b0a6ba3784b77a5c4803cee39f252b9d0b336515e392aef8de48671deebea5"
KINDS = ("original", *READERS)
ENDPOINTS = ("sewn_full", "exact_full")


def evaluate(i, r, p, h, texts):
    truth = annotated(
        structure(json.loads(r["geometry_text"])), truth=expected(*reference(r))
    )
    goals = {s: rings(truth, s) for s in (True, False)}
    scores = {}
    for src, ms in METHODS.items():
        d = None if p[src] is None else structure(json.loads(texts[src][i - 1]))
        vals = {}
        cache = {}
        for m in ms:
            old = h["scores"][src][m]
            if (d is None) != bool(not old["valid"]):
                raise ValueError("Rejection drift")
            for k in KINDS:
                row = dict(old)
                if d is not None:
                    ops = p[src][m][k]
                    if [o[:3] for o in ops] != [o[:3] for o in p[src][m]["original"]]:
                        raise ValueError("Changed role")
                    token = json.dumps(ops)
                    if token not in cache:
                        source = annotated(d, ops=relative(d, ops))
                        levels = {}
                        for name, s in (("sewn", True), ("exact", False)):
                            code = match(rings(source, s), goals[s])
                            levels.update(
                                {
                                    name + "_" + f: int(code >= j)
                                    for j, f in enumerate(STAGES, 1)
                                }
                            )
                        cache[token] = levels
                    row.update(cache[token])
                if any(
                    row[f] != old[f]
                    for f in FIELDS
                    if k == "original" or f not in ENDPOINTS
                ):
                    raise ValueError("Original or directed result changed")
                vals[m + "_" + k] = row
        scores[src] = vals
    return {"unseen": h["unseen"], "novel": h["novel"], "scores": scores}


def gate(idx):
    a = idx["shape_contour"]
    g = a["sewn_full"] - idx["graph_contour"]["sewn_full"]
    c = a["sewn_full"] - idx["procedure_contour"]["sewn_full"]
    p = a["sewn_full"] - idx["procedure_original"]["sewn_full"]
    b = a["exact_full"] - idx["procedure_contour"]["exact_full"]
    return {
        "vs_graph": g,
        "vs_lookup": c,
        "vs_original_lookup": p,
        "boundary_delta": b,
        "advance": int(g >= 5 and min(c, p, b) >= 0),
    }


def tables(rows):
    counts = []
    effects = []
    rng = np.random.default_rng(1212)
    for sub, n in SUBSETS:
        g = [r for r in rows if sub == "all" or r[sub]]
        if n != len(g):
            raise ValueError("Wrong subset")
        w = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
        for src, ms in METHODS.items():
            common = {"subset": sub, "source": src}
            vals = {}
            for m in ms:
                for k in KINDS:
                    name = m + "_" + k
                    scores = [r["scores"][src][name] for r in g]
                    counts.append(
                        {
                            **common,
                            "method": name,
                            "n": n,
                            **{
                                f: sum(v[f] for v in scores) for f in ("valid", *FIELDS)
                            },
                        }
                    )
                    vals[name] = np.array([[v[f] for f in ENDPOINTS] for v in scores])
            comps = (
                [(m + "_" + k, m + "_original") for m in ms for k in READERS]
                + [
                    ("shape_" + k, m + "_" + k)
                    for k in READERS
                    for m in ms
                    if m != "shape"
                ]
                + [("shape_contour", "procedure_original")]
            )
            for a, b in comps:
                d = vals[a] - vals[b]
                lo, hi = np.percentile(w @ d, [2.5, 97.5], axis=0)
                for j, f in enumerate(ENDPOINTS):
                    x = d[:, j]
                    effects.append(
                        {
                            **common,
                            "method": a,
                            "control": b,
                            "metric": f,
                            "delta": int(x.sum()),
                            "gain": int(sum(x > 0)),
                            "loss": int(sum(x < 0)),
                            "lo": round(float(lo[j]), 3),
                            "hi": round(float(hi[j]), 3),
                        }
                    )
    idx = {
        r["method"]: r
        for r in counts
        if r["subset"] == "all" and r["source"] == "geometry"
    }
    return {
        "cross_totals.csv": counts,
        "cross_pairs.csv": effects,
        "cross_gate.csv": [gate(idx)],
    }


def run(val, adr, refs, root, first, published):
    hashes, source, _, cases, texts, truth = load_sources(val, adr, refs)
    src = root / "cycle_amounts"
    prev = root / "shape_scores"
    out = root / "cross_scores"
    m, pf = inputs(src, "all", "predict_cycle_amounts")
    history, of = inputs(prev, "all", "grade_cycle_shape")
    if (
        digest(src / "all/done.json") != PRED
        or digest(prev / "all/done.json") != OLD
        or digest(PLAN) != m["plan"]
        or digest(refs) != history["refs"]
    ):
        raise ValueError("Wrong cohort")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "pred": PRED,
        "prev": OLD,
        "refs": digest(refs),
        "drawings": hashes,
        "helpers": {
            **history["helpers"],
            **signature(("predict_cycle_amounts", "grade_cycle_shape")),
        },
    }

    def sig(name):
        return [pf[name], of[name]]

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
        print("Reproduced scalar crossover")
        return

    def one(i, name):
        p = checked(src, pf, i)
        h = checked(prev, of, i)
        r = truth[i - 1]
        if r["design_id"] != cases[i - 1]["design_id"] or p["input"] != [
            source(i)[2]["draw8"],
            h["input"][0],
        ]:
            raise ValueError("Different drawing")
        return {"input": sig(name), **evaluate(i, r, p, h, texts)}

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
