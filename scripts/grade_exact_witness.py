"""Compare autonomous, supplied and shifted plans using independent geometric assignment."""

import argparse
import json
from pathlib import Path

from audit_sewn_order import levels
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_exact_witness import FIXED, PROTOCOL, pairs, store_rows
from draw_port_stream import checked
from grade_common_start import declarations
from grade_cone import (
    as_trace,
    cohort,
    expected,
    failures,
    geometry,
    initial,
    mapping_of,
    program,
    reference,
    structure,
)
from grade_redraw import BASE, assess, blank, project_metrics
from plan_conditional_links import private
from predict_stitch_program import digest
from run_free_boundary import attempt
from score_anonymous_beam import shape
from seam_fragments import signature

from sewable.gen.stitch_program import compact

SOURCES = {
    "exact_witness": "draw_exact_witness",
    "draw": "draw_conditional_links",
    "typed_construction_grade": "grade_typed_construction",
    "full_incidence": "full_incidence",
    "plans": "plan_conditional_links",
}
FIELDS = (
    "complete",
    "t2",
    "strict",
    "verified",
    "self_pass",
    "full_rule",
    "joint",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)


def privileged(item, ref, truth, top):
    d = item["drawing"]
    if d["status"] != "ok":
        return blank("drawing_failed")
    base, tr, p = initial(d, *truth, None)
    trace = as_trace(tr)
    ctx = mapping_of(p, ref, trace)
    ops = declarations(p, trace["oracle"])
    sol = attempt(p, ops, True, True)
    z, q, detail = geometry(p, ctx, trace, base, failures(p), sol, 1)
    s = program(q, z, ops, expected(*truth), d["geometry"]["stitches"], trace, 1)
    if s["full_rule"] != base["complete"]:
        raise ValueError("Transfer mismatch")
    return {
        "scores": project_metrics(s, top),
        "proof": {"initial": tr, "ops": ops, "solution": sol, "final": detail},
    }


def evaluate(items, sig, ref, pilot):
    a, b, g, inc, original = items
    if not (
        a["input"]["draw"] == g["input"]["draw"] == sig["draw"]
        and a["input"]["plans"] == b["input"] == sig["plans"]
        and a["input"]["full_incidence"] == sig["full_incidence"]
        and a["novel"] == (inc["target"] != "seen")
    ):
        raise ValueError("Unpaired")
    target = structure(json.loads(ref["geometry_text"]))
    truth = reference(ref)
    tokens = original["plans"]["joint"]["actions"]
    joint = levels(shape(tokens), target)
    old = project_metrics(g["scores"]["separate"], joint)
    parent = b["drawings"][b["owners"]["joint"]]["entries"]["separate"]
    if pilot and assess(parent, ref, truth, target, joint)["scores"] != old:
        raise ValueError("Changed autonomous scores")
    scores = {"joint": {**old, "exact": joint["exact"]}}
    proof = {}
    exact = levels(target, target)
    for k in ["direct", "shift", "witness"] if a["novel"] else ["direct", "shift"]:
        owner = a["owners"][k]
        t = a["actions"][k]
        if owner is None:
            if t is not None or k != "witness":
                raise ValueError("Missing drawing")
            scores[k] = {**blank("unsupported")["scores"], "exact": 0}
            continue
        if not levels(shape(t), target)["exact"] or (k == "shift" and owner != k):
            raise ValueError("Wrong supplied stream")
        if owner == k:
            result = assess(a["entries"][k], ref, truth, target, exact)
            scores[k] = {**result["scores"], "exact": 1}
            proof[k] = result["proof"]
        else:
            if (
                owner == "shift"
                or t != (tokens if owner == "joint" else a["actions"][owner])
                or not scores[owner]["exact"]
            ):
                raise ValueError("Bad reuse")
            scores[k] = scores[owner]
            proof[k] = {"owner": owner}
    owner = a["owners"]["direct"]
    entry = parent if owner == "joint" else a["entries"]["direct"]
    extra = privileged(entry, ref, truth, exact)
    scores["declared"] = {**extra["scores"], "exact": 1}
    proof["declared"] = extra["proof"]
    earlier = g["proof"]["separate"] if owner == "joint" else proof["direct"]
    if extra["proof"] and compact(extra["proof"]["initial"]) != compact(
        earlier["initial"]
    ):
        raise ValueError("Changed correspondence")
    return {
        "scores": scores,
        "proof": proof,
        "counts": list(map(len, target)),
        "novel": a["novel"],
        "partner": a["partner"],
        "same": int(a["novel"] and a["actions"]["direct"] == a["actions"]["witness"]),
    }


def tables(rows):
    results = []
    contrasts = []
    for flag, tag in ((True, "novel"), (False, "familiar")):
        subset = [r for r in rows if r["novel"] == flag]
        if len(subset) != 42:
            raise ValueError("Lost comparison")
        for k in subset[0]["scores"]:
            z = [r["scores"][k] for r in subset]
            total = {v: sum(s[v] for s in z) for v in z[0]}
            for f in ("iou_ppm", "f1_ppm"):
                total[f] = round(total[f] / len(z))
            results.append({"support": tag, "method": k, "n": len(z), **total})
            if k == "direct":
                continue
            for m in FIELDS:
                d = [r["scores"][k][m] - r["scores"]["direct"][m] for r in subset]
                contrasts.append(
                    {
                        "support": tag,
                        "method": k,
                        "vs": "direct",
                        "metric": m,
                        "higher": sum(v > 0 for v in d),
                        "lower": sum(v < 0 for v in d),
                        "sum_diff": sum(d),
                    }
                )
    lookup = {r["rank"]: r for r in rows}
    pairs = [(r, lookup[r["partner"]]) for r in rows if r["novel"]]
    if len(lookup) != 84 or any(
        b["novel"] or b["partner"] != a["rank"] for a, b in pairs
    ):
        raise ValueError("Wrong controls")
    stats = {
        "pairs": len(pairs),
        "same_actions": sum(a["same"] for a, b in pairs),
        "same_counts": sum(a["counts"] == b["counts"] for a, b in pairs),
    }
    for i, k in enumerate(("panels", "stitches")):
        stats[k + "_abs_diff"] = sum(
            abs(a["counts"][i] - b["counts"][i]) for a, b in pairs
        )
    for m in FIELDS:
        d = [a["scores"]["direct"][m] - b["scores"]["direct"][m] for a, b in pairs]
        contrasts.append(
            {
                "support": "matched",
                "method": "novel",
                "vs": "familiar",
                "metric": m,
                "higher": sum(v > 0 for v in d),
                "lower": sum(v < 0 for v in d),
                "sum_diff": sum(d),
            }
        )
    return {
        "witness_scores.csv": results,
        "witness_pairs.csv": contrasts,
        "witness_design.csv": [stats],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    meta = src["exact_witness"][0]
    if not (
        meta["plan"] == digest(PROTOCOL)
        and meta["paired"] == digest(paired / "paired.json")
        and meta["refs"] == digest(refs)
        and hashes["typed_construction_grade"] == BASE
        and all(
            meta["sources"][k] == v == digest(root / k / "all/done.json")
            for k, v in FIXED.items()
        )
        and hashes["plans"] == meta["sources"]["plans"]
    ):
        raise ValueError("Changed archives")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **meta["helpers"],
            **src["typed_construction_grade"][0]["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "audit_sewn_order",
                    "grade_redraw",
                    "grade_common_start",
                    "grade_cone",
                    "grade_neutral_joint",
                    "check_plan_evidence",
                )
            ),
        },
        "sources": hashes,
        "plan": meta["plan"],
    }
    out = root / "exact_witness_grade"
    truth = cohort(paired, refs)
    matches = pairs(root, src["full_incidence"][1], truth)
    if published:
        m, index = inputs(out, "all", Path(__file__).stem)
        if m != stamp:
            raise ValueError("Changed study")
    rows = []
    for j, (u, v) in enumerate(matches[:2] if first else matches):
        for i, p in ((u, v), (v, u)):
            name = f"case_{i:03d}.json"
            sig = {k: f[name] for k, (_, f) in src.items()}
            if published:
                row = checked(out, index, i)
            else:
                items = [checked(root / k, f, i) for k, (_, f) in src.items()]
                row = {
                    "rank": i,
                    "input": sig,
                    **evaluate(items, sig, truth[i - 1], j < 2),
                }
            if row["partner"] != p or row["input"] != sig or row["novel"] != (i == u):
                raise ValueError("Pair drift")
            rows.append(row)
        if not published and (first or (j + 1) % 5 == 0):
            print("graded pairs", j + 1, flush=True)
    t = {} if first else tables(rows)
    if published:
        for k, records in t.items():
            if any(
                render(records) != f.read_bytes()
                for f in (out / "all" / k, Path("reports") / k)
            ):
                raise ValueError("Changed result")
        print("Verified supplied plans")
    else:
        store_rows(out, stamp, rows, first, t)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
