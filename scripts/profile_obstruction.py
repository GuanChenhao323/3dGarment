"""Necessary conditions for any nonnegative weight on the learned degree error."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import load
from check_plan_evidence import render
from check_slot_incidence import signature_key, trace
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from profile_energy import features as matrix
from profile_energy import penalty, tails
from propose_bundle_graphs import FIT, Search
from seam_fragments import signature
from train_pair_readout import backbone
from train_profile import HEADS, restore

SOURCES = {
    "profile_conditioning": "profile_conditioning",
    "count_conditioning_v2": "count_conditioning",
    "profile_grade": "grade_profile",
    "profile_draw": "plan_profile",
    "full_incidence": "full_incidence",
}


def intersect(target, others, tol=1e-5):
    # A slack on both coordinates conservatively includes near-parallel lines.
    lo, hi = 0.0, math.inf
    for f, r in others:
        a = target[0] - f - tol
        b = target[1] - r - tol
        if b > 0:
            hi = min(hi, -a / b)
        elif b < 0:
            lo = max(lo, -a / b)
        elif a > 0:
            return None
        if hi < lo:
            return None
    return [lo, None if math.isinf(hi) else hi]


def evaluate(src, sig, search, z, mat, ps):
    profile, totals, grade, draw, inventory = src
    if (
        profile["input"] != sig["count_conditioning_v2"]
        or totals["input"] != sig["full_incidence"]
        or grade["input"]["profile_draw"] != sig["profile_draw"]
        or grade["input"]["full_incidence"] != sig["full_incidence"]
        or draw["input"] != inventory["input"][0]
    ):
        raise ValueError("Unpaired")
    costs = search.costs(z)

    def line(item):
        idx = search.offsets[:-1] + item["picks"]
        b = search.unpack(idx, *costs)
        if item["actions"] != b["actions"] or b["fine"] != item["fine"]:
            raise ValueError("Different objective")
        d = signature_key(trace(b["actions"]))
        y = np.bincount(d, minlength=len(ps))
        if not np.array_equal(y, np.asarray(mat[:, idx].sum(1)).ravel()):
            raise ValueError("Degree mismatch")
        return [b["fine"], penalty(y, ps)]

    target = line(profile["plan"])
    plans = {**totals["plans"], **draw["plans"]}
    witnesses = {k: line(v) for k, v in plans.items() if "actions" in v}
    if not all(k in witnesses for k in ("joint", *HEADS)):
        raise ValueError("Missing baseline")
    s = grade["scores"]
    x = draw["plans"]["profile"]
    if (
        abs(sum(witnesses["profile"]) - x["objective"]) > 1e-5
        or abs(sum(witnesses["joint"]) - x["parent_objective"]) > 1e-5
    ):
        raise ValueError("Changed weight one")
    joint = intersect(target, [witnesses["joint"]])
    whole = intersect(target, witnesses.values())
    if (
        target[0] < witnesses["joint"][0] - 1e-5
        or sum(target) < sum(witnesses["profile"]) - 1e-5
    ):
        raise ValueError("Invalid optimum")
    if s["profile"]["degrees"] and (
        not whole or abs(sum(target) - sum(witnesses["profile"])) > 1e-5
    ):
        raise ValueError("Lost observed match")
    if s["joint"]["degrees"] and (not whole or whole[0] > 0):
        raise ValueError("Lost initial match")
    return {
        "initial": s["joint"]["incidence"],
        "final": s["profile"]["incidence"],
        "oracle": profile["scores"]["profile"]["incidence"],
        "target": target,
        "witnesses": witnesses,
        "joint": joint,
        "whole": whole,
    }


def tables(rows):
    table = []
    for tag in ("all", "initial_miss", "remaining", "oracle_recoverable"):
        g = [
            v
            for v in rows
            if tag == "all"
            or (tag == "initial_miss" and not v["initial"])
            or (tag == "remaining" and not v["final"])
            or (tag == "oracle_recoverable" and v["oracle"] and not v["final"])
        ]
        s = {
            "support": tag,
            "n": len(g),
            "oracle_graph": sum(x["oracle"] for x in g),
            "excluded_joint": sum(x["joint"] is None for x in g),
            "excluded_any": sum(x["whole"] is None for x in g),
            "allowed": sum(x["whole"] is not None for x in g),
            "need_higher": sum(bool(x["whole"]) and x["whole"][0] > 1 for x in g),
        }
        table.append(s)
    if len(rows) == 42 and [a["n"] for a in table[:3]] != [42, 36, 34]:
        raise ValueError("Wrong strata")
    return {"profile_obstruction.csv": table}


@torch.no_grad()
def run(features, data, serial, plain, fit, root, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    (a, _), (b, _), (g, _), (m, _), (_, f) = src.values()
    if (
        a["previous"] != hashes["count_conditioning_v2"]
        or b["inputs"] != hashes["full_incidence"]
        or m["weights"] != digest(root / "profile_fit/all/done.json")
        or m["fit"] != FIT
        or FIT != digest(fit / "all/done.json")
        or any(g["sources"][k] != hashes[k] for k in ("profile_draw", "full_incidence"))
    ):
        raise ValueError("Changed sources")
    ranks = [
        i
        for i in range(1, 501)
        if checked(root / "full_incidence", f, i)["target"] != "seen"
    ]
    if len(ranks) != 42:
        raise ValueError("Different cases")
    out = root / "profile_obstruction"
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/profile-obstruction.md")),
        "sources": hashes,
        "helpers": {
            **m["helpers"],
            **a["helpers"],
            **signature((*SOURCES.values(), "check_slot_incidence", "profile_energy")),
        },
    }
    if published:
        old, h = inputs(out, "all", Path(__file__).stem)
        if stamp != old:
            raise ValueError("Changed script")
        for name, rows in tables([checked(out, h, i) for i in ranks]).items():
            if (
                render(rows) != (out / "all" / name).read_bytes()
                or render(rows) != (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Changed results")
        print("Verified intersections")
        return
    _, x, cfg = backbone(features, data, serial, plain, "val")
    net, keys, vocab = load(fit, data, plain, cfg, x)
    search = Search(keys, vocab)
    models, widths = restore(root, data, plain, cfg, x)
    scores = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    pred = models["profile"](x).double().sigmoid().numpy()
    mat = matrix(search, len(widths["profile"]))
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    saved = {}
    rows = []
    for i in ranks[:4] if first else ranks:
        name = f"case_{i:03d}.json"
        sig = {k: files[name] for k, (_, files) in src.items()}
        items = [checked(root / k, files, i) for k, (_, files) in src.items()]
        res = evaluate(
            items,
            sig,
            search,
            scores[i - 1],
            mat,
            tails(pred[i - 1], widths["profile"]),
        )
        row = {"rank": i, "input": sig, "source": digest(out / "protocol.json"), **res}
        if old and i in ranks[:4] and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    summary = tables(rows)
    finish(out, "first" if first else "all", saved, summary)
    print(render(summary["profile_obstruction.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "fit", "root"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
