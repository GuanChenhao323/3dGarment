"""Evaluate new arc heads on held geometry using the archived cyclic checks."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_gather_retrieval import PREV
from audit_ordered_instructions import annotated, match, rings
from bound_monotone_gathers import SEAL
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_gather_vectors import assignment, correct, fits, substitute
from ordered_drawings import relative
from paired8_transfer import load_sources
from paired_program_peers import archive
from predict_arc_targets import CROSS, FIT, PLAN, PRED, READERS
from predict_stitch_program import digest, read
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

NEW = "85521564e046d121ddc819f5f320560509f6a661390fa2483a4387639f6746bf"
NAMES = ("contour", "image", *READERS)
METRICS = ("sewn", "boundary", "correct")


def error(pred, ref):
    if not (np.all(pred > 0) and np.all(ref > 0)):
        raise ValueError("Nonpositive lengths")
    d = np.log(pred / ref)
    return [abs(d.mean(1)).mean(), abs(d[:, 0] - d[:, 1]).mean(), abs(d).mean()]


def diagnostic(groups, assignments, plans, grid):
    if not groups or not assignments:
        return None
    samples = {
        "generated": np.array([[g["d"], g["r"]] for g in groups]),
        **{k: np.array(plans[k])[:, 1:] for k in READERS},
    }
    errors = {k: [] for k in samples}
    possible = []
    for req in assignments:
        truth = np.array(
            [[sum(z[k] for z in items) for k in ("x", "y")] for items in req]
        )
        possible.append(
            all(
                np.logical_and.reduce([fits(z, grid) for z in items]).any()
                for items in req
            )
        )
        for k, v in samples.items():
            errors[k].append(error(v, truth))
    return {
        "error": {k: np.mean(v, 0).tolist() for k, v in errors.items()},
        "grid": int(any(possible)),
        "all_grid": int(all(possible)),
    }


def evaluate(r, text, c, plans, prev, old, w, grid):
    if not (
        (c is not None) == (plans is not None) == (prev is not None) == old["valid"]
    ):
        raise ValueError("Changed acceptance")
    groups = prev["groups"] if prev else []
    ops = c["shape"]["contour"] if c else []
    assignments = [
        assignment(groups, ops, a)
        for a in w["maps"].get("shape", [])
        if all(z["original"] for z in a if z["kind"] == "ease")
    ]
    if bool(assignments) != old["eligible"]:
        raise ValueError("Changed eligibility")
    if c:
        data = structure(json.loads(text))
        target = annotated(
            structure(json.loads(r["geometry_text"])), truth=expected(*reference(r))
        )
        goals = {s: rings(target, s) for s in (True, False)}
        for k in READERS:
            for g, (v, d, b) in zip(groups, plans[k], strict=True):
                if v < 1.1 or not np.isclose(d / b, v):
                    raise ValueError("Inconsistent nominal arcs")
                g["values"][k] = v
    scores = {}
    cache = {}
    for m in NAMES:
        changed = substitute(ops, groups, m)
        key = json.dumps(changed)
        if key not in cache:
            hit = {
                "sewn": 0,
                "boundary": 0,
                "correct": correct(changed, groups, assignments),
            }
            if c:
                src = annotated(data, ops=relative(data, changed))
                for k, s in (("sewn", True), ("boundary", False)):
                    hit[k] = int(match(rings(src, s), goals[s]) == 4)
            if hit["sewn"] != int(bool(assignments) and hit["correct"] == len(groups)):
                raise ValueError("Inconsistent witness")
            cache[key] = hit
        scores[m] = cache[key]
        # Both experiments use a shifted image, but their estimators differ.
        if m in ("contour", "image") and scores[m] != old["scores"][m]:
            raise ValueError("Old score mismatch")
    return {
        "scores": scores,
        "valid": old["valid"],
        "nonmodal": old["nonmodal"],
        "eligible": bool(assignments),
        "groups": len(groups),
        "diagnostic": diagnostic(groups, assignments, plans, grid),
    }


def tables(rows):
    rng = np.random.default_rng(1212)
    counts = []
    effects = []
    diag = []
    for sub, n in (("all", 500), ("nonmodal", 303)):
        items = [r for r in rows if sub == "all" or r["nonmodal"]]
        if len(items) != n:
            raise ValueError("Denominator")
        eligible = [r for r in items if r["eligible"]]
        total = sum(r["groups"] for r in eligible)
        if (len(eligible), total) != ((132, 210) if sub == "all" else (48, 176)):
            raise ValueError("Eligibility")
        w = rng.multinomial(n, np.full(n, 1 / n), size=10000)
        z = {
            m: np.array([[r["scores"][m][k] for k in METRICS] for r in items])
            for m in NAMES
        }
        for m, a in z.items():
            retained = int(sum((a[:, 0] == 1) & (z["contour"][:, 0] == 1)))
            counts.append(
                {
                    "subset": sub,
                    "method": m,
                    "n": n,
                    "valid": sum(r["valid"] for r in items),
                    "eligible": len(eligible),
                    "pairs": total,
                    **dict(zip(METRICS, a.sum(0).tolist(), strict=True)),
                    "retained": retained,
                    "new": int(a[:, 0].sum()) - retained,
                }
            )
            if m == "interval":
                continue
            delta = z["interval"] - a
            lo, hi = np.percentile(w @ delta, [2.5, 97.5], axis=0)
            for j, k in enumerate(METRICS):
                effects.append(
                    {
                        "subset": sub,
                        "control": m,
                        "metric": k,
                        "gain": int(sum(delta[:, j] > 0)),
                        "loss": int(sum(delta[:, j] < 0)),
                        "delta": int(delta[:, j].sum()),
                        "lo": round(float(lo[j]), 4),
                        "hi": round(float(hi[j]), 4),
                    }
                )
        g = [r for r in eligible if r["diagnostic"]]
        if len(g) != sum(r["groups"] > 0 for r in eligible):
            raise ValueError("Missing measurement")
        for m in ("generated", *READERS):
            errs = np.array([r["diagnostic"]["error"][m] for r in g])
            diag.append(
                {
                    "subset": sub,
                    "method": m,
                    "n": len(g),
                    "grid_any": sum(r["diagnostic"]["grid"] for r in g),
                    "grid_all": sum(r["diagnostic"]["all_grid"] for r in g),
                    "sewn": sum(r["scores"][m]["sewn"] for r in g)
                    if m != "generated"
                    else "",
                    **dict(
                        zip(
                            ("scale", "ratio", "arcs"),
                            np.round(errs.mean(0), 6).tolist(),
                            strict=True,
                        )
                    ),
                }
            )
    lookup = {(r["subset"], r["method"]): r for r in counts}
    a = lookup["all", "interval"]
    b = lookup["all", "contour"]
    gate = {
        "sewn": a["sewn"] - b["sewn"],
        "boundary": a["boundary"] - b["boundary"],
        **{
            m: lookup["nonmodal", "interval"]["sewn"] - lookup["nonmodal", m]["sewn"]
            for m in NAMES
            if m not in ("interval", "contour")
        },
    }
    gate["advance"] = int(
        gate["sewn"] >= 5
        and gate["boundary"] >= 0
        and min(gate[m] for m in NAMES if m not in ("interval", "contour")) > 0
    )
    return {
        "archead_totals.csv": counts,
        "archead_effects.csv": effects,
        "archead_errors.csv": diag,
        "archead_gate.csv": [gate],
    }


def run(val, adr, refs, root, first, published):
    paths = [
        ("arc_target_predictions", "predict_arc_targets", NEW),
        ("vector_scores", "grade_gather_vectors", PREV),
        ("vector_predictions", "predict_gather_vectors", PRED),
        ("gather_witnesses", "enumerate_gather_witnesses", SEAL),
        ("cycle_amounts", "predict_cycle_amounts", CROSS),
    ]
    hashes, source, _, cases, texts, truth = load_sources(val, adr, refs)
    sources = []
    for folder, script, seal in paths:
        path = root / folder
        if digest(path / "all/done.json") != seal:
            raise ValueError("Changed archive")
        meta, files = inputs(path, "all", script)
        if script == "grade_gather_vectors" and meta["refs"] != digest(refs):
            raise ValueError("Reference mismatch")
        sources.append((path, files))
    fit = root / "arc_target_fit/all/done.json"
    if digest(fit) != FIT:
        raise ValueError("Changed training")
    grid = np.array(read(fit)["grid"])
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "fit": FIT,
        "drawings": hashes,
        "refs": digest(refs),
        "sources": [list(p) for p in paths],
        "helpers": signature(
            (
                "predict_arc_targets",
                "train_arc_targets",
                "predict_gather_vectors",
                "grade_gather_vectors",
                "audit_ordered_instructions",
                "paired8_transfer",
                "paired_program_peers",
                "score_stitch_program",
                "score_rule_recovery",
                "ordered_drawings",
                "stitch_topology",
                "draw_port_stream",
                "audit_gather_retrieval",
            )
        ),
    }
    out = root / "arc_target_scores"

    def sig(name):
        return [s[name] for _, s in sources]

    if published:
        record, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if record != stamp or any(
            r["input"] != sig(f"case_{i:03d}.json") for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Wrong archive")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced arc target results")
        return

    def one(i, name):
        p, h, b, w, c = [checked(path, files, i) for path, files in sources]
        inputsig = sig(name)
        r = truth[i - 1]
        if not (
            r["design_id"] == b["design"] == p["design"] == cases[i - 1]["design_id"]
            and p["input"] == h["input"][1::-1] == [inputsig[4], inputsig[2]]
            and h["input"][3] == inputsig[3]
            and source(i)[2]["draw8"] == c["input"][0]
        ):
            raise ValueError("Different design")
        return {
            "input": inputsig,
            **evaluate(
                r,
                texts["geometry"][i - 1],
                c["geometry"],
                p["pred"],
                b["plan"],
                h,
                w,
                grid,
            ),
        }

    archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for f in sorted(folder.glob("*.csv")):
        print(f.name, digest(f))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
