"""Counterbalance which endpoint receives a sparse seam error on disjoint designs."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from learn_paired_panel_repairs import load
from prepare_recovered_drapes import record_json
from repair_single_endpoint import choices, propose
from score_repair_geometry import samples


def key(*fields):
    return hashlib.sha256(json.dumps(fields).encode()).digest()


def move_vertex(geo, side, tip, signed_mm):
    """Keep absolute Bezier controls fixed, including shared endpoint incidences."""
    obj = copy.deepcopy(geo)
    panel = next(p for p in obj["panels"] if p["name"] == side[0])
    verts = np.asarray(panel["verts"], dtype=float)
    ends = panel.get("ep", [(i, (i + 1) % len(verts)) for i in range(len(verts))])
    a, b = ends[side[1]]
    direction = verts[b] - verts[a]
    norm = np.linalg.norm(direction)
    if norm < 1e-7:
        return None
    # Even coordinate increments preserve the input grid for quadratic offsets.
    dx = 2 * np.rint(signed_mm * direction / (2 * norm))
    j = b if tip == "end" else a
    dx = dx if tip == "end" else -dx
    verts[j] += dx
    panel["verts"][j] = verts[j].tolist()
    for token, (a, b) in zip(panel["edges"], ends, strict=True):
        if token[0] == "quad":
            token[1] = (
                np.asarray(token[1]) - 0.5 * ((a == j) + (b == j)) * dx
            ).tolist()
        elif token[0] == "cubic":
            if a == j:
                token[1] = (np.asarray(token[1]) - dx).tolist()
            if b == j:
                token[2] = (np.asarray(token[2]) - dx).tolist()
    return obj


def measured(raw, geo):
    for s in geo["stitches"]:
        s[3:] = [round(raw.edge(tuple(ref)).length(), 1) for ref in s[:2]]


def run(a):
    import torch
    import learn_named_seam_context as named
    from attribute_repair_support import valid_seams
    from measure_secondary_gather_edit import decode

    torch.set_num_threads(1)
    roster = set(json.loads(a.roster.read_text())["ids"])
    ids = sorted(roster, key=lambda k: key(k, "orientation-cohort-v1"))[: a.designs]
    records, parity, pred = (
        selected_rows(f, None, set(ids))
        for f in (a.clean, a.parity_records, a.parity_predictions)
    )
    state = torch.load(a.network, map_location="cpu", weights_only=True)
    proto = state["protocol"]
    if proto["mode"] != "named_edges":
        raise ValueError("Expected the named-edge comparator")
    net = named.IdentifierModel("named_edges", len(proto["vocabulary"]))
    net.load_state_dict(state["weights"])
    net.eval()
    models, meta = load(a.weights)
    if {r["design_id"] for r in records.values()} & set(meta["designs"]):
        raise ValueError("Training and test design overlap")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "ids": ids,
            "cohort": len(roster),
            "target_mm": 8,
            "network": hashlib.sha256(a.network.read_bytes()).hexdigest(),
            "regressor": hashlib.sha256(a.weights.read_bytes()).hexdigest(),
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
    with torch.inference_mode():
        for rid in ids[: a.limit]:
            dest = a.out / (hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json")
            if dest.exists():
                continue

            def predict(geo):
                return json.dumps(
                    {"constraints": named.predict(net, geo, proto["vocabulary"])}
                )

            if predict(json.loads(parity[rid]["geometry_text"])) != pred[rid]["text"]:
                raise ValueError("Prediction parity failed")
            r = records[rid]
            target = r["messages"][-1]["content"][0]["text"]
            program = relations(target)
            source = json.loads(r["geometry_text"])
            clean, graph = decode(target, r["geometry_text"])
            clean_valid, _ = valid_seams(clean, graph)
            ref = samples(clean)
            rows = []
            for kind in ("seam_equal", "gather"):
                options = [
                    k
                    for k in clean_valid
                    if len(program.get(k, [])) == 1 and program[k][0][0] == kind
                ]
                if not options:
                    continue
                k = min(options, key=lambda k: key(rid, kind, k))
                h = key(rid, kind, "damage")
                side = k[h[0] % 2]
                sign = 1 if h[1] % 2 else -1
                for tip in ("start", "end"):
                    geo = move_vertex(source, side, tip, 8 * sign)
                    if geo is None:
                        rows.append({"kind": kind, "tip": tip, "skip": "zero_chord"})
                        continue
                    raw, _ = decode(target, json.dumps(geo))
                    measured(raw, geo)
                    before, _ = valid_seams(raw, graph)
                    start = samples(raw)
                    unchanged = np.linalg.norm(start - ref, axis=1) <= 1e-6
                    row = {
                        "kind": kind,
                        "tip": tip,
                        "pair": k,
                        "side": side,
                        "failed": k not in before,
                        "raw_mae": float(np.linalg.norm(start - ref, axis=1).mean()),
                        "arms": {},
                    }
                    for provider, labels in (
                        ("named", relations(predict(geo))),
                        ("program", program),
                    ):
                        proposals = choices(raw, geo, labels, models, 10)
                        for policy in ("prior", "either", "minimum"):
                            fixed, bad = propose(raw, proposals, policy)
                            valid, _ = valid_seams(fixed, graph)
                            err = np.linalg.norm(samples(fixed) - ref, axis=1)
                            row["arms"][provider + "_" + policy] = dict(
                                passed=k in valid,
                                lost=len(before - valid),
                                lost_original=len((before & clean_valid) - valid),
                                fallback=bad,
                                untouched=int((err[unchanged] > 1).sum()),
                                mae=float(err.mean()),
                            )
                    rows.append(row)
            record_json(dest, {"id": rid, "rows": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "roster",
        "clean",
        "parity-records",
        "parity-predictions",
        "network",
        "weights",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--designs", type=int, default=64)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
