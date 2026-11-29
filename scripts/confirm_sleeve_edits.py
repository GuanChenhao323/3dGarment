"""Test sleeve coefficient sharing on all damaged-gather designs outside the development edit roster."""

import argparse
import hashlib
import json
from pathlib import Path

from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from condition_gather_edit import dimension
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import view_identity
from learn_paired_panel_repairs import implicated_edges, load, proposed
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from probe_budget_feasibility import probe_pattern
from propagate_mirrored_gather import propagate_sleeve_cap
from repair_with_contextual_amounts import bilateral, repair_from_peer_amount
from sewable.check import check_pattern
from sewable.solver import SolverConfig, accepted, solve
from sewable.solver.edit import prepare_edit


def grade(pattern, graph, oracle, short, long, factor, wanted):
    p, g, cfg, _ = prepare_edit(
        pattern,
        graph,
        dimension("observed_short_dimension", short, wanted),
        SolverConfig(max_move_mm=5, move_budget="fail"),
    )
    result = solve(p, g, cfg)
    q = result.pattern if accepted(result) else p
    ok = bool(accepted(result))
    retry = None
    if result.reason == "moved_too_much":
        evidence, alternative = probe_pattern(p, g, oracle, cfg, result)
        retry = evidence["selected"]
        if alternative is not None:
            ok = True
            q = alternative
    summary = check_pattern(q, oracle).to_json()["summary"]
    program = all(summary[k]["status"] in ("pass", "warn") for k in ("T0", "T1", "T2"))
    y, x = q.edge(short).length(), q.edge(long).length()
    return {
        "accepted": ok,
        "program": program,
        "target": abs(y - wanted) <= 0.1 and abs(x / factor - y) <= 3,
        "short_mm": y,
        "long_mm": x,
        "reason": result.reason,
        "retry": retry,
    }


def run(a):
    parent = json.loads(a.repair_roster.read_text())
    dev = set(json.loads(a.excluded.read_text())["ids"])
    if len(dev) != 35:
        raise ValueError("Expected full development roster")
    roster = set(parent["ids"])
    blocked = {s + ":geo2con" for s in dev}
    if not blocked <= roster:
        raise ValueError("Development roster is not nested")
    ids = sorted(
        roster - blocked,
        key=lambda k: hashlib.sha256(("sleeve-confirm-v1" + k).encode()).digest(),
    )
    full = set(json.loads(a.full.read_text())["ids"])
    clean, dam, pred = (
        selected_rows(p, None, full) for p in (a.clean, a.damaged, a.predictions)
    )
    identity = hashlib.sha256(
        json.dumps([(k, v["text"]) for k, v in sorted(pred.items())]).encode()
    ).hexdigest()
    prediction_match = identity == parent["predictions"]
    if a.official_decoded:
        from evaluate_frozen_repair import load_completed

        official, decoded = load_completed(a.official_decoded)
        raw = a.official_decoded / "raw.jsonl"
        prediction_match = (
            raw.resolve() == a.predictions.resolve()
            and hashlib.sha256(raw.read_bytes()).hexdigest() == parent["predictions"]
            and hashlib.sha256(
                (a.official_decoded / "batch_protocol.json").read_bytes()
            ).hexdigest()
            == parent["decoder"]
            and official["adapter_sha256"] == parent["adapter"]
            and set(decoded) == full
        )
    if (
        view_identity(clean) != parent["clean"]
        or view_identity(dam) != parent["damage"]
        or not prediction_match
        or hashlib.sha256(a.weights.read_bytes()).hexdigest() != parent["weights"]
    ):
        raise ValueError("Unmatched frozen development inputs")
    models, meta = load(a.weights)
    if {clean[r]["design_id"] for r in ids} & set(meta["designs"]):
        raise ValueError("Training overlap")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "ids": ids,
            "excluded": sorted(dev),
            "predictions": identity,
            "weights": parent["weights"],
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "target": "one hash-selected newly failed program gather per eligible garment",
            "arms": ["original", "target_only", "mirrored_sleeve_cap"],
            "edits": [0, 5],
            "native_budget": True,
            **(
                {
                    "official_decoder": parent["decoder"],
                    "adapter": parent["adapter"],
                    "restricted_policy": "original unless group_updates exceeds one",
                }
                if a.official_decoded
                else {}
            ),
        },
    )
    for rid in ids[: a.limit]:
        file = a.out / (hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json")
        if file.exists():
            continue
        g = dam[rid]["geometry_text"]
        truth = clean[rid]["messages"][-1]["content"][0]["text"]
        if clean[rid]["messages"][-1] != dam[rid]["messages"][-1]:
            raise ValueError("Unmatched program")
        ref, oracle = decode(truth, clean[rid]["geometry_text"])
        raw, _ = decode(truth, g)
        cv, _ = valid_seams(ref, oracle)
        dv, _ = valid_seams(raw, oracle)
        decl = relations(truth)
        elig = [
            k
            for k in cv - dv
            if len(decl.get(k, [])) == 1 and decl[k][0][0] == "gather"
        ]
        row = {"id": rid, "eligible_gathers": len(elig), "arms": {}}
        if elig:
            k = min(
                elig,
                key=lambda k: hashlib.sha256(json.dumps([rid, k]).encode()).digest(),
            )
            target = decl[k][0]
            long, short = map(tuple, target[1:3])
            row["pair"] = list(map(list, k))
            geo = json.loads(g)
            text = pred[rid]["text"]
            try:
                gl = relations(text)
                _, base = decode(text, g)
                old, _ = proposed(
                    raw, geo, {}, models, "geometry", implicated_edges(geo, gl)
                )
                fixed = repair_from_peer_amount(
                    raw, geo, gl, models, old, "quieter_peer"
                )
                graphs = {
                    "original": base,
                    "target_only": base,
                    "mirrored_sleeve_cap": base,
                }
                updates = bilateral(geo, gl, models)["quieter_peer"]
                cs = gl.get(k, [])
                row["target_update"] = False
                row["group_updates"] = 0
                if len(cs) == 1 and cs[0][0] == "gather":
                    edge = tuple(map(tuple, cs[0][1:3]))
                    if edge in updates:
                        revised = json.loads(text)
                        for c in revised["constraints"]:
                            if c[:3] == cs[0][:3]:
                                c[3] = updates[edge]
                        _, shared = decode(json.dumps(revised), g)
                        graphs["target_only"] = shared
                        graphs["mirrored_sleeve_cap"], changes = propagate_sleeve_cap(
                            fixed, base, shared, edge, updates[edge], True
                        )
                        row.update(target_update=True, group_updates=len(changes or []))
                cache = {}
                for arm, graph in graphs.items():
                    signature = json.dumps(graph.to_json(), sort_keys=True)
                    if signature not in cache:
                        cache[signature] = [
                            grade(
                                fixed,
                                graph,
                                oracle,
                                short,
                                long,
                                target[3],
                                raw.edge(short).length() + delta,
                            )
                            for delta in (0, 5)
                        ]
                    row["arms"][arm] = cache[signature]
            except (
                ValueError,
                TypeError,
                IndexError,
                KeyError,
                RuntimeError,
                ArithmeticError,
            ) as error:
                row["failure"] = repr(error)
        record_json(file, row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "clean",
        "damaged",
        "predictions",
        "weights",
        "full",
        "excluded",
        "repair-roster",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--official-decoded", type=Path)
    run(p.parse_args())
