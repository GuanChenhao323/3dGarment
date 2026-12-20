"""Check decisions made using contact residuals against independent commands."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_arc_factors import effect
from audit_arc_transfer import SCORES, group_hits
from audit_ordered_instructions import annotated, match, rings
from bound_monotone_gathers import SEAL
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_gather_vectors import assignment, correct, substitute
from ordered_drawings import relative
from paired8_transfer import load_sources
from paired_program_peers import archive
from predict_stitch_program import digest
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from select_arc_targets import CROSS, MODES, NETS, PLAN, PRED
from stitch_topology import structure

DECISIONS = "ca3d83c913c1611654662ad75e2d9d093b3838d41f764b8999e7348890be8a60"


def possible(choices, assignments, m):
    return int(
        any(
            all(
                group_hits(
                    np.array(d["menus"][m]), [(z["t"], z["y"]) for z in items]
                ).any()
                for d, items in zip(choices, req, strict=True)
            )
            for req in assignments
        )
    )


def evaluate(r, text, dec, old, prev, c, w):
    if not ((dec is not None) == (c is not None) == old["valid"]):
        raise ValueError("Rejection drift")
    groups = prev["groups"] if prev else []
    ops = c["shape"]["contour"] if c else []
    assignments = [
        assignment(groups, ops, a)
        for a in w["maps"].get("shape", [])
        if all(z["original"] for z in a if z["kind"] == "ease")
    ]
    for g, d in zip(groups, dec or [], strict=True):
        g["values"].update(d["values"])
    if c:
        data = structure(json.loads(text))
        target = annotated(
            structure(json.loads(r["geometry_text"])), truth=expected(*reference(r))
        )
        goals = {s: rings(target, s) for s in (True, False)}
    scores = {}
    cache = {}
    for m in MODES:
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
                raise ValueError("Inconsistent verdict")
            cache[key] = hit
        scores[m] = cache[key]
        if m in old["scores"] and scores[m] != old["scores"][m]:
            raise ValueError("Replay failed")
    upper = {m: possible(dec or [], assignments, m) for m in NETS}
    for m in NETS:
        checks = (
            [m, "contact", "minimum", "total"] if m == "interval" else [m, m + "_pick"]
        )
        if any(scores[k]["sewn"] > upper[m] for k in checks):
            raise ValueError("Choice outside menu")
    return {
        "scores": scores,
        "nonmodal": old["nonmodal"],
        "eligible": bool(assignments),
        "groups": len(groups),
        "upper": upper,
        "errors": {m: [d["errors"][m] for d in dec or []] for m in MODES},
    }


def tables(rows):
    totals = []
    effects = []
    ceiling = []
    rng = np.random.default_rng(1212)
    for sub, n in (("all", 500), ("nonmodal", 303)):
        g = [r for r in rows if sub == "all" or r["nonmodal"]]
        if len(g) != n:
            raise ValueError("Denominator")
        w = rng.multinomial(n, np.full(n, 1 / n), size=10000)
        h = [r for r in g if r["groups"]]
        e = [r for r in h if r["eligible"]]
        for m in MODES:
            errors = [z for r in h for z in r["errors"][m]]
            worst = [max(r["errors"][m]) for r in h]
            totals.append(
                {
                    "subset": sub,
                    "method": m,
                    "n": n,
                    **{
                        k: sum(r["scores"][m][k] for r in g)
                        for k in ("sewn", "boundary", "correct")
                    },
                    "drawings": len(h),
                    "groups": len(errors),
                    "within": sum(x <= 3 for x in errors),
                    "all_within": sum(x <= 3 for x in worst),
                    "mean_max_mm": round(float(np.mean(worst)), 5),
                    "median_max_mm": round(float(np.median(worst)), 5),
                }
            )
            if m != "contact":
                for k in ("sewn", "boundary", "correct"):
                    d = np.array(
                        [r["scores"]["contact"][k] - r["scores"][m][k] for r in g]
                    )
                    effects.append(
                        {"subset": sub, "control": m, "metric": k, **effect(d, w)}
                    )
        for m in NETS:
            arm = "contact" if m == "interval" else m + "_pick"
            ceiling.append(
                {
                    "subset": sub,
                    "method": m,
                    "eligible_gather": len(e),
                    "first": sum(r["scores"][m]["sewn"] for r in e),
                    "selected": sum(r["scores"][arm]["sewn"] for r in e),
                    "possible": sum(r["upper"][m] for r in e),
                }
            )
    return {
        "arcpick_totals.csv": totals,
        "arcpick_effects.csv": effects,
        "arcpick_limits.csv": ceiling,
    }


def run(val, adr, refs, root, first, published):
    paths = [
        ("arc_contact", "select_arc_targets", DECISIONS),
        ("arc_target_scores", "grade_arc_targets", SCORES),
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
        if script == "grade_arc_targets" and meta["refs"] != digest(refs):
            raise ValueError("Reference mismatch")
        sources.append((path, files))
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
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
                "audit_arc_transfer",
                "select_arc_targets",
                "audit_arc_factors",
                "grade_arc_targets",
            )
        ),
    }
    out = root / "arc_contact_scores"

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
        print("Reproduced contact selection")
        return

    def one(i, name):
        p, h, b, w, c = [checked(path, files, i) for path, files in sources]
        inputsig = sig(name)
        r = truth[i - 1]
        if not (
            r["design_id"] == b["design"] == cases[i - 1]["design_id"]
            and p["input"] == [h["input"][0], inputsig[2], inputsig[4]]
            and h["input"][2:] == inputsig[2:]
            and source(i)[2]["draw8"] == c["input"][0]
        ):
            raise ValueError("Different design")
        return {
            "input": inputsig,
            **evaluate(
                r,
                texts["geometry"][i - 1],
                p["decisions"],
                h,
                b["plan"],
                c["geometry"],
                w,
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
