"""Check how many training designs can jointly supply a generated plan's missing options."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_option_distance import choices
from audit_ordered_instructions import annotated, rings
from boundary_bundles import train_rows
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_components import footprint
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from option_distance import Model, prepare
from option_sources import columns, solve, switches
from ordered_dictionary import Library
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from rank_seam_probability import PLANS
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from train_panel_rebalance import ORIGINAL

from sewable.gen.stitch_program import compact

SPEC = Path("docs/option-sources.md")
DIST = "05f21199d7ba79ad7faf93d0e7cb8baaf73cebbfe00ea6f3a47af158defc0885"
NEIGHBORS = "3ae76264cd02ace1afc5874fe612a15f9345122738b2262b731deda0419bf20a"
MODES = ("bank", "nearest", "shift")


def evaluate(lib, ports, training, pool, old, near, shift, ref):
    sol = old["result"].get("structure")
    if sol is None:
        return {"distance": -1}
    d = sol["distance"]
    if not d:
        return {"distance": 0}
    dec = lib.dec
    menu = choices(dec, pool)
    dest = columns(dec, sol["witness"])
    if dest[~menu[dest]].tolist() != sol["missing"] or len(sol["missing"]) != d:
        raise ValueError("Stored distance changed")
    bases = [dec.offsets[:-1] + c["picks"] for c in pool["candidates"]]
    switch = switches(dec, ports, bases, dest, menu, training)
    target = annotated(
        structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
    )
    model = Model(lib, prepare(lib, target), 1)
    truth = rings(target, False), rings(target, True)
    results = {}
    for mode, ids in zip(MODES, (np.arange(len(training)), near, shift), strict=True):
        if (
            len(set(ids)) != (10000 if mode == "bank" else 64)
            or min(ids) < 0
            or max(ids) >= len(training)
        ):
            raise ValueError("Wrong training support")
        z = solve(model, truth, menu, training, ids)
        if z and (len(z["outside"]) < d or z["n"] < 1):
            raise ValueError("Improved old lower bound")
        if mode == "bank" and (not z or z["n"] > d):
            # A fallback group absence can be unavailable in actual training examples.
            if any(not (training[:, dec.groups[c]] == c).any() for c in sol["missing"]):
                raise ValueError("Unavailable dictionary option, check absence")
            raise ValueError("Training witness not reached")
        if z and mode != "bank" and z["n"] < results["bank"]["n"]:
            raise ValueError("Non-nested optimum")
        results[mode] = z
    return {"distance": d, "switch": switch, "sources": results}


def counts(rows):
    coupled = []
    coverage = []
    paired = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(g) != n:
            raise ValueError("Changed denominator")
        eligible = [r for r in g if r["distance"] > 0]
        zero = sum(r["distance"] == 0 for r in g)
        for threshold in (1, 6):
            t = [r for r in eligible if r["distance"] >= threshold]
            parts = [[p for p in r["switch"]["parts"] if p["outside"]] for r in t]
            coupled.append(
                {
                    "support": tag,
                    "min_distance": threshold,
                    "n": len(t),
                    "outside": sum(r["distance"] for r in t),
                    "one": sum(len(v) == 1 for v in parts),
                    "two": sum(len(v) == 2 for v in parts),
                    "three_plus": sum(len(v) > 2 for v in parts),
                    "parts": sum(map(len, parts)),
                    "internal_only": sum(len(r["switch"]["parts"]) for r in t)
                    - sum(map(len, parts)),
                    "direct": sum(p["direct"] for v in parts for p in v),
                    "multi_outside": sum(
                        p["outside"] for v in parts for p in v if p["outside"] >= 2
                    ),
                    "supported_parts": sum(p["support"] > 0 for v in parts for p in v),
                    "all_supported": sum(
                        all(p["support"] > 0 for p in v) for v in parts
                    ),
                    "all_mixes": sum(r["switch"]["box"] for r in t),
                }
            )
        for m in MODES:
            vals = [r["sources"][m]["n"] for r in eligible if r["sources"][m]]
            coverage.append(
                {
                    "support": tag,
                    "mode": m,
                    "n": n,
                    "dictionary_excluded": n - zero - len(eligible),
                    "already": zero,
                    "need": len(eligible),
                    "one": vals.count(1),
                    "two": vals.count(2),
                    "three": vals.count(3),
                    "four_plus": sum(v >= 4 for v in vals),
                    "unavailable": len(eligible) - len(vals),
                    "max": max(vals, default=0),
                }
            )
        for k in (1, 2, 10000):

            def ok(r, m, k=k):
                return int(bool(r["sources"][m]) and r["sources"][m]["n"] <= k)

            diffs = [ok(r, "nearest") - ok(r, "shift") for r in eligible]
            paired.append(
                {
                    "support": tag,
                    "budget": k,
                    "eligible": len(eligible),
                    "gain": diffs.count(1),
                    "loss": diffs.count(-1),
                    "net": sum(diffs),
                }
            )
    nv = [row for row in coverage if row["support"] == "novel"]
    a, b, c = nv
    if b["need"] != 32:
        raise ValueError("Wrong novel cohort")
    decision = {
        "retrieval": int(b["one"] >= 8 and b["one"] - c["one"] >= 4),
        "multiple": int(a["one"] * 2 < a["need"]),
    }
    return {
        "sourcebound_blocks.csv": coupled,
        "sourcebound_counts.csv": coverage,
        "sourcebound_pairs.csv": paired,
        "sourcebound_gate.csv": [decision],
    }


def run(data, paired, root, refs, published):
    private(root)
    torch.set_num_threads(1)
    p = root / "edge_budget_plans"
    q = root / "option_distance"
    f = root / "port_components"
    a, af = inputs(p, "all", "rank_edge_budgets")
    b, bf = inputs(q, "all", "audit_option_distance")
    c, cf = inputs(f, "all", "draw_port_components")
    fit = root / "typed_fit/all/done.json"
    config = read(data / "protocol.json")
    if not (
        digest(p / "all/done.json") == PLANS
        and digest(q / "all/done.json") == DIST
        and digest(f / "all/done.json") == NEIGHBORS
        and digest(fit) == ORIGINAL == c["fit"]
        and digest(paired / "paired.json")
        == c["paired"]
        == a["paired"]
        == config["paired"]
    ):
        raise ValueError("Study mismatch")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": [PLANS, DIST, NEIGHBORS, ORIGINAL],
        "refs": digest(refs),
        "train": digest(data / "protocol.json"),
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **c["helpers"],
            **signature(
                (
                    "audit_option_distance",
                    "option_sources",
                    "draw_port_components",
                    "boundary_bundles",
                    "ordered_dictionary",
                    "option_distance",
                )
            ),
        },
    }
    out = root / "option_sources"
    if published:
        before, idx = inputs(out, "all", Path(__file__).stem)
        if before != meta:
            raise ValueError("Study drift")
    train = read(fit)
    keys, vocab, y, _ = train_rows(data, paired, config, 10000)
    if compact([keys, vocab]) != compact([train["keys"], train["vocab"]]):
        raise ValueError("Option drift")
    lib = Library(Search(keys, vocab), train["bank"])
    ports = footprint(lib.dec)
    truth = cohort(paired, refs)
    training = y.numpy()
    for first in [False] if published else [True, False]:
        rows = []
        for i in PILOT if first else range(1, 501):
            other = (i - 1 + 250) % 500 + 1
            pool = checked(p, af, i)
            old = checked(q, bf, i)
            own = checked(f, cf, i)
            shifted = checked(f, cf, other)
            key = f"case_{i:03d}.json"
            if own["rotated"] != shifted["neighbors"][:8] or af[key] != old["input"][0]:
                raise ValueError("Paired design drift")
            r = evaluate(
                lib,
                ports,
                training,
                pool,
                old,
                own["neighbors"],
                shifted["neighbors"],
                truth[i - 1],
            )
            row = {
                "rank": i,
                "input": [bf[key], cf[key], cf[f"case_{other:03d}.json"]],
                "novel": old["novel"],
                "unseen": old["unseen"],
                **r,
            }
            row = json.loads(json.dumps(row))
            if published and checked(out, idx, i) != {
                **row,
                "source": digest(out / "protocol.json"),
            }:
                raise ValueError("Different witness")
            rows.append(row)
        t = {} if first else counts(rows)
        if published:
            for k, v in t.items():
                if (
                    not render(v)
                    == (Path("reports") / k).read_bytes()
                    == (out / "all" / k).read_bytes()
                ):
                    raise ValueError("Report drift")
            print("Verified all source objectives, witnesses and reports")
            return
        seal(out, meta, rows, first, t)
        for k in t:
            print(k, digest(out / "all" / k))
        print(digest(out / ("first" if first else "all") / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "paired", "root", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
