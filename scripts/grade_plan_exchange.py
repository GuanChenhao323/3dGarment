"""Grade two sealed four-output exchange policies on unchanged reference contours."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_bundle_counts import vocabulary
from audit_ratio_assembly import GRADE, PRED
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_typed_links import METRICS, SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from propose_plan_exchange import METHODS, SPEC, select
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from train_panel_rebalance import ORIGINAL

AUDIT = "9def2b4ead2d5999fb454fc05d53fce90684477d3b4b094dbdc51fff68e4fa25"
SELECTED = "d24eb47bdde1ae25cf16f44a88d2839004f25595da6599775fb898040bd970a8"
BASES = ("sum", "base", "new")
COMPARE = ("anchor", "new", "sum", "base")
FIELDS = ("both", "incidence", "oriented", "exact")


def grade(dec, plans, old, pred, target, diag):
    costs = np.zeros_like(dec.ind, dtype=float)

    def score(v):
        ids = dec.offsets[:-1] + v["picks"]
        if dec.unpack(ids, costs, costs)["actions"] != v["actions"]:
            raise ValueError("Recompile failure")
        z = tally(v, target, plans["new"]["candidates"][0]["actions"])
        return {k: z[k] for k in METRICS}

    results = {}
    for mode in BASES:
        a = [score(v) for v in plans[mode]["candidates"]]
        if a != old[mode]["scores"]:
            raise ValueError("Old scores changed")
        results[mode] = {k: max(z[k] for z in a) for k in FIELDS}
    original = [
        tuple((dec.offsets[:-1] + v["picks"]).tolist())
        for v in plans["new"]["candidates"]
    ]
    allowed = {j for t in original for j in t}
    catalog = {tuple(c): pairs for c, pairs in pred["catalog"]}
    if len(catalog) != len(pred["catalog"]) or any(
        not set(t) <= allowed for t in catalog
    ):
        raise ValueError("Outside parent pool")
    gap = bool(old["new"]["stats"]["pooled"] and not results["new"]["oriented"])
    if gap != (diag is not None):
        raise ValueError("Gap disagreement")
    for mode in METHODS:
        policy = pred["methods"][mode]
        outputs = policy["outputs"]
        chosen = [tuple((dec.offsets[:-1] + v["picks"]).tolist()) for v in outputs]
        if (chosen, policy["n"]) != select(dec, list(catalog), catalog, original, mode):
            raise ValueError("Different choices")
        if any(
            (t in original) != (v["original"] >= 0) or catalog[t] != v["pairs"]
            for t, v in zip(chosen, outputs, strict=True)
        ):
            raise ValueError("Bad source trace")
        scores = [score(v) for v in outputs]
        z = {k: max(s[k] for s in scores) for k in FIELDS}
        origin = next((j for j, v in enumerate(scores) if v["oriented"]), None)
        if z["oriented"] and (
            not old["new"]["stats"]["pooled"]
            or gap
            and (not diag["single"] or mode == "anchor" and not diag["first_pair"])
        ):
            raise ValueError("Unexpected new hit")
        added = sum(t not in original for t in chosen)
        results[mode] = {
            **z,
            "scores": scores,
            "first_hit": origin,
            "changed": int(added > 0),
            "added": added,
            "internal": policy["n"],
        }
    return {
        "results": results,
        "gap": gap,
        "off_anchor": bool(gap and diag["parents"] == 2 and not diag["first_pair"]),
    }


def tables(rows):
    counts = []
    effects = []
    recovery = []
    for tag, n in SUPPORT.items():
        cases = [r for r in rows if tag == "all" or r[tag]]
        if len(cases) != n:
            raise ValueError("Missing designs")
        g = [r["results"] for r in cases]
        for m in (*BASES, *METHODS):
            counts.append(
                {
                    "support": tag,
                    "n": n,
                    "method": m,
                    **{k: sum(v[m][k] for v in g) for k in FIELDS},
                    **{
                        k: sum(v[m][k] for v in g) if m in METHODS else ""
                        for k in ("internal", "added", "changed")
                    },
                }
            )
        keys = [(m, k) for m in COMPARE for k in FIELDS]
        d = np.array([[v["any"][k] - v[m][k] for m, k in keys] for v in g])
        for (m, k), col, t in zip(
            keys, d.T, cluster([r["group"] for r in cases], d), strict=True
        ):
            effects.append(
                {
                    "support": tag,
                    "control": m,
                    "metric": k,
                    "gain": int((col > 0).sum()),
                    "loss": int((col < 0).sum()),
                    **{j: t[j] for j in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")},
                }
            )
        for label in ("gap", "off_anchor"):
            sub = [r["results"] for r in cases if r[label]]
            recovery.append(
                {
                    "support": tag,
                    "subset": label,
                    "n": len(sub),
                    **{m: sum(v[m]["oriented"] for v in sub) for m in METHODS},
                }
            )
    if [r["n"] for r in recovery] != [48, 34, 11, 4, 5, 3]:
        raise ValueError("Changed subgroup")
    s = {(v["support"], v["method"]): v for v in counts}

    def diff(tag, control, key="oriented"):
        return s[tag, "any"][key] - s[tag, control][key]

    gate = (
        all(diff("novel", k) > 0 for k in ("new", "anchor", "base"))
        and diff("novel", "sum") >= 3
        and min(diff(t, "new") for t in ("all", "unseen")) >= 0
        and diff("all", "sum", "exact") >= -5
    )
    return {
        "exchangeplan_counts.csv": counts,
        "exchangeplan_effects.csv": effects,
        "exchangeplan_gaps.csv": recovery,
        "exchangeplan_gate.csv": [{"advance": int(gate)}],
    }


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        "option_ratio": ("propose_option_ratio", PRED),
        "option_ratio_grade": ("grade_option_ratio", GRADE),
        "plan_exchange": ("propose_plan_exchange", SELECTED),
        "ratio_assembly": ("audit_ratio_assembly", AUDIT),
    }
    helpers = {}
    files = {}
    meta = {}
    for k, (script, sha) in sources.items():
        meta[k], files[k] = inputs(root / k, "all", script)
        if digest(root / k / "all/done.json") != sha:
            raise ValueError("Different archive")
        helpers.update(meta[k]["helpers"])
    aud = root / "ratio_assembly/results.json"
    fit = root / "typed_fit/all/done.json"
    if (
        digest(aud) != files["ratio_assembly"]["results.json"]
        or digest(fit) != ORIGINAL
        or not digest(paired / "paired.json")
        == meta["option_ratio"]["paired"]
        == meta["plan_exchange"]["paired"]
        or digest(refs) != meta["ratio_assembly"]["refs"]
        or digest(SPEC) != meta["plan_exchange"]["spec"]
    ):
        raise ValueError("Changed evaluation")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "inputs": [PRED, GRADE, AUDIT, SELECTED, ORIGINAL],
        "helpers": {
            **helpers,
            **signature(
                tuple(v[0] for v in sources.values())
                + ("cluster_plan_rules", "grade_conditional_links")
            ),
        },
    }
    out = root / "plan_exchange_grade"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Replay drift")
    diag = {v["rank"]: v for v in read(aud)["new"]}
    dec = Search(*vocabulary(read(fit)))
    refs = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        p, g, h = [checked(root / k, files[k], i) for k in list(sources)[:3]]
        sig = [files[k][f"case_{i:03d}.json"] for k in list(sources)[:3]]
        if not sig[0] == g["input"][0] == h["input"] or (
            i in diag and diag[i]["inputs"] != sig[:2]
        ):
            raise ValueError("Mixed designs")
        target = structure(json.loads(refs[i - 1]["geometry_text"]))
        v = grade(dec, p["plans"], g["results"], h, target, diag.get(i))
        row = {
            "rank": i,
            "inputs": sig,
            **v,
            **{k: g[k] for k in ("group", "unseen", "novel")},
        }
        if published and checked(out, idx, i) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed output")
        rows.append(row)
    tab = {} if first else tables(rows)
    if published:
        for k, v in tab.items():
            if (
                not render(v)
                == (out / "all" / k).read_bytes()
                == (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed report")
        print("All five lists, exchange decisions and reference outcomes verified")
        return
    seal(out, stamp, rows, first, tab)
    for k in tab:
        print(k, digest(out / "all" / k))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
