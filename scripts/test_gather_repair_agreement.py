"""Test a second model's veto on proposed repairs, including damage that it misses."""

import argparse
import json
from collections import Counter
from pathlib import Path

from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from evaluate_frozen_repair import load_completed
from infer_shared_construction_factors import oriented_lengths
from learn_panel_seam_context import predict
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from replay_gather_factors_across_views import emitted
from sewable.check.seamline import seam_line_residual
from transfer_sleeve_witnesses import held_out_models


def decide(g, peer, lengths):
    vetoes = set()
    if len(g) != 1 or g[0][0] != "gather":
        return vetoes
    _, long, short, factor = g[0]
    endpoints = (tuple(long), tuple(short))
    if endpoints not in lengths:
        return vetoes
    x, y = lengths[endpoints]
    residual = seam_line_residual("gather", x, y, factor)
    if residual <= 3:
        return vetoes
    for limit in (4, 6):
        if residual <= limit:
            vetoes.add(f"tolerance_{limit}mm")
    if len(peer) != 1 or g[0][:3] != peer[0][:3]:
        return vetoes
    peer_bad = seam_line_residual("gather", x, y, peer[0][3]) > 3
    opposite = (x - factor * y) * (x - peer[0][3] * y) < 0
    if not peer_bad:
        vetoes.add("peer_veto")
        for limit in (4, 6):
            if residual <= limit:
                vetoes.add(f"peer_{limit}mm")
    if not peer_bad or opposite:
        vetoes.add("same_direction")
    return vetoes


def response_to_length(net, geo, index, op):
    stitch = geo["stitches"][index]
    side = 0 if stitch[0] == op[1] else 1
    if stitch[side] != op[1] or stitch[1 - side] != op[2]:
        raise ValueError("Unexpected target orientation")
    long, short = stitch[3 + side], stitch[4 - side]
    if long <= 1:
        return None
    values = []
    for delta in (-1, 1):
        rows = list(geo["stitches"])
        item = list(stitch)
        item[3 + side] = long + delta
        rows[index] = item
        estimated = predict(net, {**geo, "stitches": rows})[index]
        if estimated[:3] != op[:3]:
            return None
        values.append(estimated[3])
    return short * (values[1] - values[0]) / 2


def run(a):
    meta, raw = load_completed(a.decoded)
    roster = read(a.grades / "summary.json")["designs"]
    if set(meta["ids"]) != set(roster):
        raise ValueError("Different graded roster")
    inputs = selected_rows(meta["records"], None, set(roster))
    net = held_out_models(
        a.archive, a.training_clean, {r["design_id"] for r in inputs.values()}
    )["paired"]
    reports = {}
    total = {}
    sensitivity = []
    for rid in meta["ids"]:
        doc = read(a.grades / (rid.split("__")[-1].split(":")[0] + ".json"))
        if doc["id"] != rid:
            raise ValueError("Different graded case")
        geo = json.loads(inputs[rid]["geometry_text"])
        sizes = oriented_lengths(geo)
        model = emitted(raw[rid])
        peer = relations(json.dumps({"constraints": predict(net, geo)}))
        decisions = {k: decide(v, peer.get(k, []), sizes) for k, v in model.items()}
        rows = doc["arms"]["generator"]["seams"]
        if a.sensitivity:
            truth = {pair(*k): (kind, bad) for k, kind, bad, *_ in rows}
            for i, stitch in enumerate(geo["stitches"]):
                k = pair(*stitch[:2])
                if "peer_veto" not in decisions.get(k, ()):
                    continue
                slope = response_to_length(net, geo, i, peer[k][0])
                if slope is not None and abs(slope) < 0.5:
                    decisions[k].add("stable_peer")
                if k in truth:
                    sensitivity.append([rid, k, *truth[k], slope])
        reports[rid] = {}
        for name in (
            "generator",
            "peer_veto",
            "same_direction",
            "tolerance_4mm",
            "peer_4mm",
            "tolerance_6mm",
            "peer_6mm",
            *(("stable_peer",) if a.sensitivity else ()),
        ):
            c = Counter()
            exact = True
            mix = True
            for k, kind, bad, pred, same, flag in rows:
                votes = decisions.get(pair(*k), ())
                if votes and not flag:
                    raise ValueError("Repair differs from official replay")
                veto = name in votes
                action = flag and not veto
                c[
                    (
                        "tp"
                        if bad and action
                        else "fn" if bad else "fp" if action else "tn"
                    )
                ] += 1
                if veto:
                    c[("lost_" if bad else "saved_") + kind] += 1
                if kind == "gather":
                    c["damaged_gathers" if bad else "intact_gathers"] += 1
                    if action:
                        c["gather_tp" if bad else "gather_fp"] += 1
                exact &= pred != "missing" and action == bad
                if (kind, bad) in (("gather", False), ("seam_equal", True)):
                    mix &= same and action == bad
            frozen = roster[rid]["generator"]
            c["mixed_ok"] = int(frozen["mixed"] and mix)
            c["exact_damage"] = int(bool(rows) and exact)
            if name == "generator" and any(
                c[k] != frozen[k] for k in ("mixed_ok", "exact_damage")
            ):
                raise ValueError("Original garment outcome changed")
            for k in ("mixed_ok", "exact_damage"):
                c[k + "_gain"] = int(c[k] > frozen[k])
                c[k + "_loss"] = int(c[k] < frozen[k])
            total.setdefault(name, Counter()).update(c)
            reports[rid][name] = dict(c)
    record_json(
        a.out,
        {
            "source": digest(Path(__file__)),
            "raw": digest(a.decoded / "raw.jsonl"),
            "peer": digest(a.archive / "paired.pt"),
            "grades": digest(a.grades / "summary.json"),
            "counts": total,
            "cases": reports,
            "length_response": sensitivity,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sensitivity", action="store_true")
    for k in ("decoded", "grades", "archive", "training-clean", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
