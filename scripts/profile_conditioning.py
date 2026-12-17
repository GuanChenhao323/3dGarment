"""Condition on unordered degrees without assigning any degree to a named slot."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import load
from check_plan_evidence import render
from check_slot_incidence import signature_key
from compare_vertex_transfer import inputs
from count_conditioning import constrain
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from propose_bundle_graphs import FIT, Search
from scipy.sparse import csc_matrix, vstack
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import structure
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact


def profile(search, degrees):
    histogram = Counter(degrees)
    if not histogram or min(degrees) < 0 or sum(degrees) % 2:
        raise ValueError("Invalid profile")
    s = constrain(search, (len(degrees), sum(degrees) // 2))
    labels = np.array(
        [
            sum(v) if len(k) == 1 and v else -1
            for k, opts in zip(s.keys, s.vocab, strict=True)
            for v in opts
        ]
    )
    # Counts over requested degrees sum to the number of present panels.
    # Thus no present slot can take a degree outside the histogram.
    mat = np.stack([labels == k for k in sorted(histogram)])
    rhs = [histogram[k] for k in sorted(histogram)]
    s.A = vstack([s.A, csc_matrix(mat)], format="csc")
    s.lo = np.r_[s.lo, rhs]
    s.hi = np.r_[s.hi, rhs]
    return s


def solve(search, base, costs, degrees):
    if signature_key(shape(base["actions"])) == degrees:
        return base
    s = profile(search, degrees)
    try:
        ids, reason = s.next_plan(costs[0], np.empty((0, len(s.ind))), base["fine"])
    except RuntimeError as exc:
        if "HiGHS Status 16: Solution limit reached" not in str(exc):
            raise
        return {"failure": "solution_limit"}
    if reason:
        return {"failure": reason}
    r = s.unpack(ids, *costs)
    if signature_key(shape(r["actions"])) != degrees:
        raise ValueError("Profile mismatch")
    return r


def evaluate(search, z, prior, target):
    costs = search.costs(z)
    b = prior["plans"]["exact_counts"]
    base = search.unpack(search.offsets[:-1] + b["picks"], *costs)
    if base != b:
        raise ValueError("Old optimum failed replay")
    wanted = signature_key(target)
    item = solve(search, base, costs, wanted)
    stats = {}
    for arm, plan in (("counts", base), ("profile", item)):
        data = shape(plan["actions"]) if "actions" in plan else None
        s = compare(data, target)
        if arm == "counts" and any(
            prior["scores"]["exact_counts"][k] != v for k, v in s.items()
        ):
            raise ValueError("Changed parent")
        stats[arm] = {
            **s,
            "degrees": int(data is not None and signature_key(data) == wanted),
            "limited": int(plan.get("failure") in ("node_limit", "solution_limit")),
            "exhausted": int(plan.get("failure") == "exhausted"),
        }
    return {"plan": item, "scores": stats}


def tables(rows):
    result = []
    for tag in ("all", "miss", "matched"):
        g = [
            r["scores"]
            for r in rows
            if tag == "all"
            or (tag == "matched") == bool(r["scores"]["counts"]["incidence"])
        ]
        if not g:
            continue
        for arm in ("counts", "profile"):
            t = {k: sum(v[arm][k] for v in g) for k in g[0][arm]}
            if (
                not len(g) == t["valid"] + t["limited"] + t["exhausted"]
                or not t["exact"]
                <= t["oriented"]
                <= t["sewn_order"]
                <= t["incidence"]
                <= t["degrees"]
                <= t["valid"]
            ):
                raise ValueError("Inconsistent hierarchy")
            result.append({"support": tag, "method": arm, "n": len(g), **t})
    return {"profile_conditioning.csv": result}


@torch.no_grad()
def run(features, data, serial, plain, fit, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = root / "profile_conditioning"
    parent = root / "count_conditioning_v2"
    past, idx = inputs(parent, "all", "count_conditioning")
    if past["inputs"] != digest(root / "full_incidence/all/done.json"):
        raise ValueError("Different parents")
    m, _ = inputs(root / "plans", "all", "plan_conditional_links")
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
        "previous": digest(parent / "all/done.json"),
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/count-conditioning-results.md")),
        "inputs": digest(root / "full_incidence/all/done.json"),
        "fit": FIT,
        "helpers": {
            **m["helpers"],
            **meta["helpers"],
            **signature(
                (
                    "count_conditioning",
                    "check_slot_incidence",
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
        print("Verified degree conditioning")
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
        rec = checked(parent, idx, i)
        if rec["input"] != g[name]:
            raise ValueError("Wrong rank")
        v = evaluate(search, logits[i - 1], rec, targets[j])
        row = json.loads(
            compact(
                {
                    "source": digest(out / "protocol.json"),
                    "rank": i,
                    "input": idx[name],
                    **v,
                }
            )
        )
        if old and i in ranks[:4] and checked(out, old, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        print("solved", j + 1, flush=True)
    summary = tables(rows)
    finish(out, "first" if first else "all", saved, summary)
    print(render(summary["profile_conditioning.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "fit", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
