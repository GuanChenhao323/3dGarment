"""Grant just the two structural totals to the frozen image planner."""

import argparse
import json
from copy import copy
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import load
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from propose_bundle_graphs import FIT, Search
from scipy.sparse import csc_matrix, vstack
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare, counts
from seam_fragments import signature
from stitch_topology import structure
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact


def constrain(search, totals):
    s = copy(search)
    rows = np.stack([s.classes * s.is_panel, s.classes * (~s.is_panel)])
    s.A = vstack([s.A, csc_matrix(rows)], format="csc")
    s.lo = np.r_[s.lo, list(totals)]
    s.hi = np.r_[s.hi, list(totals)]
    return s


def solve(search, base, costs, totals):
    if counts(shape(base["actions"])) == totals:
        return base
    s = constrain(search, totals)
    try:
        ids, reason = s.next_plan(costs[0], np.empty((0, len(s.ind))), base["fine"])
    except RuntimeError as exc:
        if "HiGHS Status 16: Solution limit reached" not in str(exc):
            raise
        return {"failure": "solution_limit"}
    if reason:
        return {"failure": reason}
    result = s.unpack(ids, *costs)
    if counts(shape(result["actions"])) != totals:
        raise ValueError("Count mismatch")
    return result


def evaluate(search, z, prior, target, shifted, old):
    costs = search.costs(z)
    base = search.unpack(search.offsets[:-1] + prior["picks"], *costs)
    if (
        base["actions"] != prior["actions"]
        or abs(base["fine"] - prior["regret"]) > 1e-5
    ):
        raise ValueError("Changed planner")
    plans = {
        "joint": base,
        "exact_counts": solve(search, base, costs, counts(target)),
        "shifted": solve(search, base, costs, shifted),
    }
    results = {}
    for k, item in plans.items():
        data = shape(item["actions"]) if "actions" in item else None
        s = compare(data, target)
        if k == "joint" and any(
            s[v] != old[v] for v in ("incidence", "oriented", "exact")
        ):
            raise ValueError("Different baseline")
        results[k] = {
            **s,
            "exhausted": int(item.get("failure") == "exhausted"),
            "limited": int(item.get("failure") in ("node_limit", "solution_limit")),
        }
    return {"plans": plans, "scores": results}


def tables(rows):
    out = []
    for tag in ("all", "familiar_counts", "novel_counts"):
        g = [r["scores"] for r in rows if tag == "all" or r["support"] == tag]
        if not g:
            continue
        for k in ("joint", "exact_counts", "shifted"):
            vals = [x[k] for x in g]
            totals = {f: sum(v[f] for v in vals) for f in vals[0]}
            if totals["valid"] + totals["limited"] + totals["exhausted"] != len(g):
                raise ValueError("Dropped case")
            out.append({"support": tag, "method": k, "n": len(g), **totals})
    return {"count_conditioning.csv": out}


@torch.no_grad()
def run(features, data, serial, plain, fit, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = root / "count_conditioning_v2"
    m, f = inputs(root / "plans", "all", "plan_conditional_links")
    meta, g = inputs(root / "full_incidence", "all", "full_incidence")
    grade, _ = inputs(root / "cone_grade", "all", "grade_cone")
    if (
        meta["sources"]["plans"] != digest(root / "plans/all/done.json")
        or meta["sources"]["cone_grade"] != digest(root / "cone_grade/all/done.json")
        or m["fit"] != FIT
        or digest(fit / "all/done.json") != FIT
        or meta["training"] != digest(data / "protocol.json")
        or grade["refs"] != digest(refs)
        or m["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed source")
    selected = {}
    for i in range(1, 501):
        r = checked(root / "full_incidence", g, i)
        if r["target"] != "seen":
            selected[i] = r
    ranks = list(selected)
    if len(ranks) != 42:
        raise ValueError("Different cohort")
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/count-conditioning.md")),
        "inputs": digest(root / "full_incidence/all/done.json"),
        "fit": FIT,
        "helpers": {
            **m["helpers"],
            **meta["helpers"],
            **signature(
                (
                    "plan_conditional_links",
                    "full_incidence",
                    "score_prefix_beam",
                    "score_anonymous_beam",
                    "propose_bundle_graphs",
                    "boundary_bundles",
                )
            ),
        },
    }
    if published:
        prev, h = inputs(out, "all", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Changed protocol")
        rows = [checked(out, h, i) for i in ranks]
        for name, table in tables(rows).items():
            if (
                render(table) != (out / "all" / name).read_bytes()
                or render(table) != (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Changed counts")
        print("Verified count conditioning")
        return
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    _, x, cfg = backbone(features, data, serial, plain, "val")
    net, keys, vocab = load(fit, data, plain, cfg, x)
    logits = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    search = Search(keys, vocab)
    truth = cohort(paired, refs)
    targets = [structure(json.loads(truth[i - 1]["geometry_text"])) for i in ranks]
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    saved = {}
    rows = []
    for j, i in enumerate(ranks[:4] if first else ranks):
        name = f"case_{i:03d}.json"
        rec = selected[i]
        if rec["input"][0] != f[name]:
            raise ValueError("Wrong rank")
        b = checked(root / "plans", f, i)["plans"]["joint"]
        v = evaluate(
            search,
            logits[i - 1],
            b,
            targets[j],
            counts(targets[(j + 21) % 42]),
            rec["totals"],
        )
        tag = (
            "novel_counts"
            if rec["target"] in ("panels", "counts")
            else "familiar_counts"
        )
        row = {"rank": i, "input": g[name], "support": tag, **v}
        row["source"] = digest(out / "protocol.json")
        row = json.loads(compact(row))
        if old and i in ranks[:4] and checked(out, old, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        print("solved", j + 1, flush=True)
    summary = tables(rows)
    finish(out, "first" if first else "all", saved, summary)
    print(render(summary["count_conditioning.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "fit", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
