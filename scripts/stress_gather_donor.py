"""Stress a gather estimate by corrupting its reference seam on the same held-out garment."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import oriented_lengths
from learn_paired_panel_repairs import implicated_edges, load, proposed
from prepare_recovered_drapes import record_json
from repair_single_endpoint import choices, guarded_proposal
from repair_with_contextual_amounts import (
    bilateral,
    counterparts,
    corroborated_sleeve,
    sleeve_halves,
)
from route_gather_donor import moving_fraction
from score_repair_geometry import samples
from test_endpoint_orientation import key, measured, move_vertex


def run(a):
    import torch
    import learn_named_seam_context as named
    from attribute_repair_support import valid_seams
    from measure_secondary_gather_edit import decode

    ids = json.loads(a.roster.read_text())["ids"]
    original = set(json.loads(a.excluded.read_text())["ids"])
    if set(ids) & original:
        raise ValueError("Overlapping design rosters")
    records = selected_rows(a.clean, None, set(ids))
    models, meta = load(a.weights)
    if {r["design_id"] for r in records.values()} & set(meta["designs"]):
        raise ValueError("Regressor training overlap")
    ref = json.loads(a.calibration.read_text())
    if {r["design_id"] for r in records.values()} & {r["design"] for r in ref["rows"]}:
        raise ValueError("Calibration overlap")
    torch.set_num_threads(1)
    state = torch.load(a.network, map_location="cpu", weights_only=True)
    v = state["protocol"]["vocabulary"]
    if state["protocol"]["mode"] != "named_edges":
        raise ValueError("Wrong predictor")
    net = named.IdentifierModel("named_edges", len(v))
    net.load_state_dict(state["weights"])
    net.eval()
    a.out.mkdir(parents=True, exist_ok=True)
    order = sorted(ids, key=lambda rid: key("donor-fault-v1", rid))
    record_json(
        a.out / "protocol.json",
        {
            "ids": order,
            "threshold": ref["threshold"],
            "network": hashlib.sha256(a.network.read_bytes()).hexdigest(),
            "weights": hashlib.sha256(a.weights.read_bytes()).hexdigest(),
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "nominal_mm": 8,
        },
    )
    for rid in order[: a.limit]:
        fname = hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json"
        if (a.out / fname).exists():
            continue
        r = records[rid]
        target = r["messages"][-1]["content"][0]["text"]
        geo = json.loads(r["geometry_text"])
        c, oracle = decode(target, r["geometry_text"])
        cv, _ = valid_seams(c, oracle)
        decl = relations(target)
        lengths = oriented_lengths(geo)
        peers = counterparts(lengths)
        candidates = []
        for edge, peer in peers.items():
            t, d = decl.get(pair(*edge), []), decl.get(pair(*peer), [])
            if (
                len(t) == len(d) == 1
                and pair(*edge) in cv
                and pair(*peer) in cv
                and t[0][0] == d[0][0] == "gather"
                and tuple(t[0][1]) == edge[0]
                and tuple(d[0][1]) == peer[0]
                and abs(t[0][3] - d[0][3]) < 1e-8
            ):
                candidates.append((edge, peer))
        result = {"id": rid, "candidates": len(candidates), "conditions": {}}
        if candidates:
            edge, peer = min(candidates, key=lambda e: key(rid, "target", e))
            k = pair(*edge)
            result.update(
                target=list(map(list, edge)),
                donor=list(map(list, peer)),
                factor=decl[k][0][3],
            )
            excluded = {x[0] for x in (*edge, *peer)}
            other = {
                x
                for s in lengths
                for x in s
                if x[0] not in excluded and c.edge(x).length() > 20
            }
            control = min(other, key=lambda x: key(rid, "other", x)) if other else None
            sibling = None
            for side in ("right", "left"):
                for half, opposite in (("f", "b"), ("b", "f")):
                    if (edge[0][0], edge[1][0]) == (
                        f"{side}_sleeve_{half}",
                        f"{side}_{half}torso",
                    ):
                        eligible = [
                            e
                            for e in lengths
                            if (e[0][0], e[1][0])
                            == (f"{side}_sleeve_{opposite}", f"{side}_{opposite}torso")
                        ]
                        if eligible:
                            sibling = max(eligible, key=lambda e: lengths[e][1])[0]
            damaged = move_vertex(geo, edge[0], "end", 8)
            if damaged is not None:
                for cond, site, mm in (
                    ("target_only", None, 0),
                    ("donor_plus", peer[0], 8),
                    ("donor_minus", peer[0], -8),
                    ("distant_plus", control, 8),
                    ("sibling_plus", sibling, 8),
                    ("both_refs_plus", sibling, 8),
                ):
                    if cond != "target_only" and site is None:
                        continue
                    obj = (
                        damaged
                        if site is None
                        else move_vertex(damaged, site, "end", mm)
                    )
                    if obj is None:
                        continue
                    if cond == "both_refs_plus":
                        obj = move_vertex(obj, peer[0], "end", 8)
                        if obj is None:
                            continue
                    raw, _ = decode(target, json.dumps(obj))
                    measured(raw, obj)
                    before, _ = valid_seams(raw, oracle)
                    with torch.inference_mode():
                        cs = named.predict(net, obj, v)
                    labels = relations(json.dumps({"constraints": cs}))
                    candidate = bilateral(obj, labels, models)["quieter_peer"]
                    comparison = {
                        "no_donor": {},
                        "routed": candidate,
                        "same_side": sleeve_halves(obj, labels)["sleeve_half_geometry"],
                        "corroborated": corroborated_sleeve(obj, labels),
                    }
                    risk = moving_fraction(obj, models)
                    score = risk is not None and risk <= ref["threshold"]
                    old, _ = proposed(
                        raw, obj, {}, models, "geometry", implicated_edges(obj, labels)
                    )
                    current = samples(raw)
                    steady = np.linalg.norm(current - samples(c), axis=1) <= 1e-6
                    active = np.max(np.linalg.norm(samples(old) - current, axis=1)) > 1
                    out = {
                        "target_failed": k not in before,
                        "donor_failed": pair(*peer) not in before,
                        "risk": risk,
                        "use_donor": bool(score),
                        "active": bool(active),
                        "has_target_update": edge in candidate,
                        "target_lengths": [raw.edge(e).length() for e in edge],
                        "donor_lengths": [raw.edge(e).length() for e in peer],
                        "arms": {},
                    }
                    for arm, estimates in comparison.items():
                        inputs = labels
                        if estimates and score and active:
                            revised = [list(x) for x in cs]
                            for row in revised:
                                if row[0] == "gather":
                                    e = tuple(map(tuple, row[1:3]))
                                    if e in estimates:
                                        row[3] = estimates[e]
                            inputs = relations(json.dumps({"constraints": revised}))
                        if active:
                            q, _ = guarded_proposal(
                                raw,
                                choices(raw, obj, inputs, models, 10, with_keys=True),
                                inputs,
                                True,
                            )
                        else:
                            q = old
                        valid, _ = valid_seams(q, oracle)
                        err = np.linalg.norm(samples(q) - samples(c), axis=1)
                        ds = inputs.get(k, [])
                        out["arms"][arm] = {
                            "target_pass": k in valid,
                            "lost": len(before - valid),
                            "untouched_over_1mm": int((err[steady] > 1).sum()),
                            "estimated": ds[0] if len(ds) == 1 else None,
                        }
                    result["conditions"][cond] = out
        record_json(a.out / fname, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "clean",
        "roster",
        "excluded",
        "calibration",
        "network",
        "weights",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
