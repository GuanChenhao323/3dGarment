"""Evaluate sealed list recall and reassembly costs on the fixed development partition."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_bundle_counts import vocabulary
from audit_ordered_instructions import annotated, rings
from audit_seam_menus import SEALED
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_typed_links import METRICS, SUPPORT
from marginal_draw import seal
from option_distance import Model, prepare
from ordered_dictionary import Library
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from propose_option_ratio import ARMS, EPS, SPEC, profile
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval
from train_panel_rebalance import ORIGINAL

DIST = "05f21199d7ba79ad7faf93d0e7cb8baaf73cebbfe00ea6f3a47af158defc0885"
FIRST = "3ab442ddb20d4442c3433992f1bba76701b5c24504f71daf38a818580e38d0b8"
TEST = ("both", "incidence", "oriented", "exact", "pooled")


def archived_structure(option):
    # grade_seam_probability also evaluates three instruction levels.
    # Compare the complete structural record for these pre-command proposals.
    if set(option) != {*METRICS, "kind", "donor", "full"}:
        raise ValueError("Unexpected archived score schema")
    if (
        not 0
        <= option["full"]
        <= option["donor"]
        <= option["kind"]
        <= option["oriented"]
        <= 1
    ):
        raise ValueError("Inconsistent archived instruction scores")
    return {k: option[k] for k in METRICS}


def evaluate(lib, model, truth, target, old, plan, mode):
    s = lib.dec
    menu = np.zeros(len(s.groups), dtype=bool)
    seen = set()
    scores = []
    base = plan["candidates"][0]
    for i, c in enumerate(plan["candidates"]):
        ids = s.offsets[:-1] + c["picks"]
        zeros = np.zeros_like(menu, dtype=float)
        if (
            s.unpack(ids, zeros, zeros)["actions"] != c["actions"]
            or profile(s, ids) in seen
        ):
            raise ValueError("Invalid proposal")
        seen.add(profile(s, ids))
        raw = tally(c, target, base["actions"])
        score = {k: raw[k] for k in METRICS}
        if (mode == "sum" or not i) and score != archived_structure(old["options"][i]):
            raise ValueError("Changed scoring")
        if i and mode != "sum":
            last = plan["steps"][i - 1][-1]
            changed = (
                int((~menu[ids]).sum())
                if mode == "new"
                else sum(a != b for a, b in zip(base["picks"], c["picks"], strict=True))
            )
            if (
                not changed
                or changed != last["gain"]
                or abs(c["fine"] - base["fine"] - last["q"] * changed) > EPS
            ):
                raise ValueError("Fractional solution mismatch")
        scores.append(score)
        menu[ids] = True
    if (len(scores) == 4) != (plan["stop"] == "width") or not 1 <= len(scores) <= 4:
        raise ValueError("Wrong list length")
    report = model.minimize(menu, truth, "both")
    d = report["distance"] if report else -1
    stats = {k: max(r[k] for r in scores) for k in METRICS}
    if stats["oriented"] and d != 0:
        raise ValueError("Missing reachable order")
    stats.update(
        pooled=int(d == 0),
        one_two=int(1 <= d <= 2),
        three_plus=int(d >= 3),
        excluded=int(d < 0),
        profiles=len(seen),
        new_options=int(menu.sum() - len(s.keys)),
        new_panels=int(menu[s.is_panel].sum() - s.panels.sum()),
        short=int(len(scores) < 4),
        limit=int(plan["stop"] == "limit"),
        iterations=int(plan["stop"] == "iterations"),
        exhausted=int(plan["stop"] == "exhausted"),
        calls=sum(map(len, plan["steps"])),
    )
    return {"scores": scores, "result": report, "stats": stats}


def measure(lib, row, old, dist, ref):
    target = structure(json.loads(ref["geometry_text"]))
    truth = annotated(target, truth=expected(*reference(ref)))
    rings_ref = rings(truth, False), rings(truth, True)
    model = Model(lib, prepare(lib, truth), 1)
    if not all(
        v["candidates"][0] == row["plans"]["sum"]["candidates"][0]
        for v in row["plans"].values()
    ):
        raise ValueError("Changed first plan")
    results = {
        k: evaluate(lib, model, rings_ref, target, old, row["plans"][k], k)
        for k in ARMS
    }
    if json.loads(json.dumps(results["sum"]["result"])) != dist["result"].get(
        "structure"
    ):
        raise ValueError("Distance replay mismatch")
    return results


def summarize(rows):
    counts = []
    pairs = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(g) != n:
            raise ValueError("Split")
        for k in ARMS:
            xs = [r["results"][k]["stats"] for r in g]
            counts.append(
                {
                    "support": tag,
                    "method": k,
                    "n": n,
                    **{j: sum(x[j] for x in xs) for j in xs[0]},
                }
            )
        spec = [(m, k) for m in ("sum", "base") for k in TEST]
        delta = np.array(
            [
                [
                    r["results"]["new"]["stats"][k] - r["results"][m]["stats"][k]
                    for m, k in spec
                ]
                for r in g
            ]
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
    scores = {(r["support"], r["method"]): r for r in counts}

    def diff(tag, k="oriented", m="sum"):
        return scores[tag, "new"][k] - scores[tag, m][k]

    advance = (
        diff("novel") >= 3
        and diff("novel", m="base") > 0
        and diff("all") >= 0
        and diff("unseen") >= 0
        and diff("all", "exact") >= -5
    )
    return {
        "optratio_counts.csv": counts,
        "optratio_pairs.csv": pairs,
        "optratio_gate.csv": [
            {
                "advance": int(advance),
                "assembly": int(not advance and diff("novel", "pooled") >= 4),
            }
        ],
    }


def run(root, paired, refs, first, published):
    private(root)
    p = root / "option_ratio"
    q = root / "seam_mass_grade"
    d = root / "option_distance"
    a, af = inputs(p, "all", "propose_option_ratio")
    b, bf = inputs(q, "all", "grade_seam_probability")
    c, cf = inputs(d, "all", "audit_option_distance")
    fit = root / "typed_fit/all/done.json"
    if not (
        digest(p / "first/done.json") == FIRST
        and len(af) == 500
        and digest(q / "all/done.json") == SEALED
        and digest(d / "all/done.json") == DIST
        and digest(paired / "paired.json") == b["paired"] == a["paired"]
        and digest(refs) == b["refs"]
        and a["spec"] == digest(SPEC)
        and digest(fit) == ORIGINAL
    ):
        raise ValueError("Source drift")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "pred": digest(p / "all/done.json"),
        "grade": SEALED,
        "distance": DIST,
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **c["helpers"],
            **signature(
                (
                    "grade_seam_probability",
                    "audit_option_distance",
                    "propose_option_ratio",
                    "grade_conditional_links",
                    "option_distance",
                )
            ),
        },
    }
    out = root / "option_ratio_grade"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Score inputs drift")
    _, pilot = inputs(p, "first", "propose_option_ratio")
    if len(pilot) != len(PILOT) or any(af[k] != v for k, v in pilot.items()):
        raise ValueError("Pilot drift")
    data = read(fit)
    lib = Library(Search(*vocabulary(data)), data["bank"])
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        old = checked(q, bf, i)
        dist = checked(d, cf, i)
        pred = checked(p, af, i)
        key = f"case_{i:03d}.json"
        if pred["input"] != old["input"][0] or dist["input"][1] != bf[key]:
            raise ValueError("Design mismatch")
        results = measure(lib, pred, old, dist, truth[i - 1])
        row = {
            "rank": i,
            "input": [af[key], bf[key], cf[key]],
            "results": results,
            **{k: old[k] for k in ("group", "unseen", "novel")},
        }
        row = json.loads(json.dumps(row))
        if published and checked(out, idx, i) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Score drift")
        rows.append(row)
    t = {} if first else summarize(rows)
    if published:
        for k, v in t.items():
            if (
                not render(v)
                == (Path("reports") / k).read_bytes()
                == (out / "all" / k).read_bytes()
            ):
                raise ValueError("Aggregate drift")
        print("Verified proposal metrics and reassembly distances")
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
