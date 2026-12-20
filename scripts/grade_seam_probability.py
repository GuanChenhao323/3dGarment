"""Score all four generated plans after selection, preserving the same procedure codes."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, match, rings
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import METRICS, SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from rank_seam_probability import PLANS, SPEC
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

CHOICE = "51deaf0d5ea05b94aed10648af5be3c7ea5e3845e77a35ee552afdae52152861"
GRADES = "8c7ce6a2a47eac5298065cd75506f1ef6c68c590450d267f2ae9f089f741d58a"
MAIN = "procedure"
TEST = ("incidence", "oriented", "kind", "donor", "full")


def evaluate(v, old, target, ring):
    sizes = {k: len(x["mask"]) for k, x in v["budgets"].items()}
    edges = [(tuple(x), tuple(y), f) for x, y, f in v["links"]]
    # The archived length table omits panels that have no sewn edges.
    dims, seams = shape(v["actions"])
    occupied = {p for x, y, _ in seams for p, _ in (x, y)}
    for i, (k, n) in enumerate(dims.items()):
        if k not in occupied:
            sizes[f"__free_{i}"] = n
    data = (sizes, edges)
    raw = compare(data, target)
    scores = {k: raw[k] for k in METRICS}
    if scores != old:
        raise ValueError("Inconsistent graph reconstruction")
    level = (
        match(rings(annotated(data, ops=v["codes"]["procedure"]), True), ring)
        if scores["oriented"]
        else 0
    )
    if int(level > 0) != scores["oriented"]:
        raise ValueError("Inconsistent sewn order")
    return dict(
        **scores, kind=int(level >= 2), donor=int(level >= 3), full=int(level == 4)
    )


def passes(counts):
    scores = {(r["support"], r["method"]): r for r in counts}

    def delta(tag, metric, m="joint"):
        return scores[tag, MAIN][metric] - scores[tag, m][metric]

    return (
        delta("all", "incidence") >= 5
        and delta("all", "full") >= 3
        and all(
            delta("all", "full", k) > 0
            for k in ("point", "measured", "equal", "shift", "fixed")
        )
        and delta("all", "oriented") >= 0
        and delta("unseen", "incidence") >= 0
        and delta("novel", "incidence") >= 1
        and delta("novel", "full") >= 0
    )


def tables(rows):
    counts = []
    pairs = []
    controls = [k for k in rows[0]["pick"] if k != MAIN]
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(g) != n:
            raise ValueError("Denominator drift")
        for m in (*controls, MAIN, "union"):
            counts.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{k: sum(r["scores"][m][k] for r in g) for k in g[0]["scores"][m]},
                }
            )
        spec = [(m, k) for m in controls for k in TEST]
        delta = np.array(
            [[r["scores"][MAIN][k] - r["scores"][m][k] for m, k in spec] for r in g]
        )
        pooled = cluster([r["group"] for r in g], delta)
        for (m, k), col, (avg, lo, hi), t in zip(
            spec, delta.T, interval(delta), pooled, strict=True
        ):
            if avg != t["delta_ppm"]:
                raise ValueError("Interval drift")
            pairs.append(
                {
                    "support": tag,
                    "control": m,
                    "metric": k,
                    "n": n,
                    "changed": sum(r["pick"][MAIN] != r["pick"][m] for r in g),
                    "gain": int(sum(col > 0)),
                    "loss": int(sum(col < 0)),
                    "delta_ppm": avg,
                    "lo_ppm": lo,
                    "hi_ppm": hi,
                    "groups": t["groups"],
                    "graph_lo": t["lo_ppm"],
                    "graph_hi": t["hi_ppm"],
                }
            )
    return {
        "mass_counts.csv": counts,
        "mass_pairs.csv": pairs,
        "mass_gate.csv": [{"draw": int(passes(counts))}],
    }


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        "edge_budget_plans": ("rank_edge_budgets", PLANS),
        "seam_probability": ("rank_seam_probability", CHOICE),
        "edge_budget_grade": ("grade_edge_budgets", GRADES),
    }
    helpers = {}
    files = {}
    for name, (script, sha) in sources.items():
        folder = root / name
        m, files[name] = inputs(folder, "all", script)
        if digest(folder / "all/done.json") != sha:
            raise ValueError("Changed inputs")
        helpers.update(m["helpers"])
        if name == "seam_probability" and (
            m["plans"] != PLANS or m["spec"] != digest(SPEC)
        ):
            raise ValueError("Plan seal")
        if name == "edge_budget_grade" and (
            m["plans"] != PLANS or m["refs"] != digest(refs)
        ):
            raise ValueError("Reference seal")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "paired": digest(paired / "paired.json"),
        "refs": digest(refs),
        "inputs": [s for _, s in sources.values()],
        "helpers": {
            **helpers,
            **signature(
                (
                    *[v[0] for v in sources.values()],
                    "audit_ordered_instructions",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "score_prefix_beam",
                    "score_anonymous_beam",
                )
            ),
        },
    }
    out = root / "seam_mass_grade"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Score inputs drift")
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        ref = truth[i - 1]
        plan, choice, old = [checked(root / key, f, i) for key, f in files.items()]
        hashes = [f[f"case_{i:03d}.json"] for f in files.values()]
        if choice["input"] != hashes[0] or old["input"][0] != hashes[0]:
            raise ValueError("Design mismatch")
        target = structure(json.loads(ref["geometry_text"]))
        ring = rings(annotated(target, truth=expected(*reference(ref))), True)
        opts = [
            evaluate(v, z, target, ring)
            for v, z in zip(plan["candidates"], old["candidates"], strict=True)
        ]
        scores = {m: opts[j] for m, j in choice["pick"].items()}
        scores["union"] = {k: max(s[k] for s in opts) for k in opts[0]}
        row = {
            "rank": i,
            "input": hashes,
            "pick": choice["pick"],
            "scores": scores,
            "options": opts,
            **{k: old[k] for k in ("group", "unseen", "novel")},
        }
        if published and checked(out, idx, i) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Score drift")
        rows.append(row)
    t = {} if first else tables(rows)
    if published:
        for k, v in t.items():
            if (
                not render(v)
                == (Path("reports") / k).read_bytes()
                == (out / "all" / k).read_bytes()
            ):
                raise ValueError("Aggregate drift")
        print("Verified 2000 development candidates and all selection metrics")
        return
    seal(out, meta, rows, first, t)
    for k in t:
        print(k, digest(out / "all" / k))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
