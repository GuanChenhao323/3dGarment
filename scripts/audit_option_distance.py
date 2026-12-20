"""Reconstruct minimum additions to the four Joint menus on development images."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audit_bundle_counts import vocabulary
from audit_ordered_instructions import annotated
from audit_seam_menus import SEALED
from boundary_bundles import compile_actions
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from option_distance import STAGES, measure
from ordered_dictionary import Library
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from rank_seam_probability import PLANS
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from train_panel_rebalance import ORIGINAL

SPEC = Path("docs/option-distance.md")
DICT = "1a6009dba1242b9c58d181f02d3a28ecb1125570217c541c61823ba5f4773173"


def choices(dec, row):
    if len(row["candidates"]) != 4:
        raise ValueError("Pool size")
    menu = np.zeros(len(dec.groups), dtype=bool)
    for plan in row["candidates"]:
        v = plan["picks"]
        ids = dec.offsets[:-1] + v
        if np.any(ids < dec.offsets[:-1]) or np.any(ids >= dec.offsets[1:]):
            raise ValueError("Choice outside vocabulary")
        actions = compile_actions(
            {k: s[j] for k, s, j in zip(dec.keys, dec.vocab, v, strict=True)}
        )
        if actions != plan["actions"]:
            raise ValueError("Unexpected vocabulary")
        menu[ids] = True
    return menu


def classify(z, old):
    if old:
        if z["structure"]["distance"] != 0:
            raise ValueError("Lost original proposal")
        return "original"
    if not z:
        return "excluded"
    if not z["structure"]["distance"]:
        return "recombine"
    p = z["panels"]["distance"] > 0
    q = z["pairs"]["distance"] > 0
    return "both" if p and q else "panels" if p else "pairs" if q else "either"


def summarize(rows):
    distribution = []
    source = []
    for support, n in SUPPORT.items():
        g = [x for x in rows if support == "all" or x[support]]
        if len(g) != n:
            raise ValueError("Wrong denominator")
        for k in (*STAGES, "panels", "pairs"):
            vals = sorted(r["result"][k]["distance"] for r in g if k in r["result"])
            distribution.append(
                {
                    "support": support,
                    "criterion": k,
                    "n": n,
                    "excluded": n - len(vals),
                    "zero": vals.count(0),
                    "one": vals.count(1),
                    "two": vals.count(2),
                    "three_five": sum(3 <= d <= 5 for d in vals),
                    "six_plus": sum(d >= 6 for d in vals),
                    "max": max(vals, default=-1),
                }
            )
        counts = Counter(r["cause"] for r in g)
        missing = [
            r["result"]["structure"]["distance"]
            for r in g
            if r["cause"] not in ("original", "excluded", "recombine")
        ]
        source.append(
            {
                "support": support,
                "n": n,
                **{
                    k: counts[k]
                    for k in (
                        "original",
                        "recombine",
                        "panels",
                        "pairs",
                        "either",
                        "both",
                        "excluded",
                    )
                },
                "missing": len(missing),
                "three_plus": sum(d >= 3 for d in missing),
            }
        )
    return {"optdist_counts.csv": distribution, "optdist_cause.csv": source}


def run(root, paired, refs, first, published):
    private(root)
    folders = {
        "edge_budget_plans": ("rank_edge_budgets", PLANS),
        "seam_mass_grade": ("grade_seam_probability", SEALED),
        "typed_vocabulary_limit": ("audit_dictionary_limit", DICT),
    }
    helpers = {}
    files = {}
    for name, (script, sha) in folders.items():
        p = root / name
        m, files[name] = inputs(p, "all", script)
        if digest(p / "all/done.json") != sha:
            raise ValueError("Stale source")
        if name != "edge_budget_plans" and (
            m["paired"] != digest(paired / "paired.json") or m["refs"] != digest(refs)
        ):
            raise ValueError("Different references")
        helpers.update(m["helpers"])
    fit = root / "typed_fit/all/done.json"
    if digest(fit) != ORIGINAL:
        raise ValueError("Typed fit changed")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": [PLANS, SEALED, DICT, ORIGINAL],
        "helpers": {
            **helpers,
            **signature(
                (
                    "option_distance",
                    "ordered_dictionary",
                    "audit_dictionary_limit",
                    "grade_seam_probability",
                    "audit_seam_menus",
                    "rank_edge_budgets",
                    "decode_boundary_bundles",
                    "train_panel_rebalance",
                )
            ),
        },
    }
    out = root / "option_distance"
    if published:
        stamp, idx = inputs(out, "all", Path(__file__).stem)
        if stamp != meta:
            raise ValueError("Stale audit")
    data = read(fit)
    lib = Library(Decoder(*vocabulary(data)), data["bank"])
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        p, old, limit = [checked(root / k, f, i) for k, f in files.items()]
        hashes = [f[f"case_{i:03d}.json"] for f in files.values()]
        if old["input"][0] != hashes[0] or any(
            old[k] != limit[k] for k in ("unseen", "novel")
        ):
            raise ValueError("Case drift")
        menu = choices(lib.dec, p)
        ref = truth[i - 1]
        target = annotated(
            structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
        )
        result = measure(lib, target, menu)
        level = sum(k in result for k in STAGES)
        if level != limit["result"]["sewn"]["level"]:
            raise ValueError(f"Case {i} dictionary mismatch {level}")
        row = {
            "rank": i,
            "input": hashes,
            "result": result,
            "cause": classify(result, old["scores"]["union"]["oriented"]),
            **{k: old[k] for k in ("novel", "unseen")},
        }
        row = json.loads(json.dumps(row))
        if published and checked(out, idx, i) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed assignment")
        rows.append(row)
        if i % 100 == 0:
            print("checked", i, flush=True)
    t = {} if first else summarize(rows)
    if published:
        for k, v in t.items():
            if (
                not render(v)
                == (Path("reports") / k).read_bytes()
                == (out / "all" / k).read_bytes()
            ):
                raise ValueError("Table drift")
        print("Verified distances and ordered witnesses for all 500 designs")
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
