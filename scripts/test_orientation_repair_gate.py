"""Measure damage-triggered repair and bilateral gather transfer on the counterbalanced cohort."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from learn_paired_panel_repairs import implicated_edges, load, proposed
from prepare_recovered_drapes import record_json
from repair_single_endpoint import choices, guarded_proposal
from repair_with_contextual_amounts import bilateral, sleeve_halves
from score_repair_geometry import samples
from summarize_endpoint_orientation import summarize


def run(a):
    from attribute_repair_support import valid_seams
    from measure_secondary_gather_edit import decode

    manifest = json.loads((a.inputs / "manifest.json").read_text())
    file = a.inputs / "inputs.jsonl"
    digest = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    protocol = json.loads((a.study / "protocol.json").read_text())
    if digest(file) != manifest["sha256"] or digest(a.weights) != protocol["regressor"]:
        raise ValueError("Different frozen inputs or regressor")
    data = selected_rows(file, None, {e["id"] for e in manifest["records"]})
    index = {(e["base"], e["kind"], e["tip"]): e for e in manifest["records"]}
    models, _ = load(a.weights)
    if a.named_model:
        import torch
        import learn_named_seam_context as named

        if digest(a.named_model) != protocol["network"]:
            raise ValueError("Different named-edge predictor")
        torch.set_num_threads(1)
        state = torch.load(a.named_model, map_location="cpu", weights_only=True)
        vocab = state["protocol"]["vocabulary"]
        net = named.IdentifierModel("named_edges", len(vocab))
        net.load_state_dict(state["weights"])
        net.eval()

        def predict(rid, geo):
            with torch.inference_mode():
                return relations(
                    json.dumps({"constraints": named.predict(net, geo, vocab)})
                )

    else:
        preds = selected_rows(a.predictions, None, set(data))

        def predict(rid, geo):
            try:
                return relations(preds[rid]["text"])
            except (ValueError, TypeError, KeyError, IndexError):
                return {}

    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "ids": protocol["ids"],
            "inputs": digest(file),
            "weights": digest(a.weights),
            "predictor": digest(a.named_model or a.predictions),
            "source": digest(Path(__file__)),
            "threshold_mm": 1.0,
            "sleeve_halves": a.sleeve_halves,
        },
    )
    for base in protocol["ids"][: a.limit]:
        fname = hashlib.sha256(base.encode()).hexdigest()[:16] + ".json"
        if (a.out / fname).exists():
            continue
        archive = json.loads((a.study / fname).read_text())
        clean = data[index[base, "clean", "identity"]["id"]]
        target = clean["messages"][-1]["content"][0]["text"]
        pristine, graph = decode(target, clean["geometry_text"])
        ref = samples(pristine)
        cv, _ = valid_seams(pristine, graph)
        rows = []
        for row in [None, *archive["rows"]]:
            if row and "skip" in row:
                rows.append(row)
                continue
            kind, tip = (row["kind"], row["tip"]) if row else ("clean", "identity")
            entry = index[base, kind, tip]
            rec = data[entry["id"]]
            g = rec["geometry_text"]
            if (
                rec["messages"][-1] != clean["messages"][-1]
                or hashlib.sha256(g.encode()).hexdigest() != entry["geometry_sha256"]
            ):
                raise ValueError("Counterfactual target or geometry mismatch")
            geo = json.loads(g)
            labels = predict(entry["id"], geo)
            raw, _ = decode(target, g)
            before, _ = valid_seams(raw, graph)
            seam = pair(*row["pair"]) if row else None
            if row and bool(seam not in before) != row["failed"]:
                raise ValueError("Different baseline seam failure")
            old, _ = proposed(
                raw, geo, {}, models, "geometry", implicated_edges(geo, labels)
            )
            start = samples(raw)
            steady = np.linalg.norm(start - ref, axis=1) <= 1e-6
            active = np.max(np.linalg.norm(samples(old) - start, axis=1)) > 1
            opts = choices(raw, geo, labels, models, 10, with_keys=True)
            guard, _ = guarded_proposal(raw, opts, labels, True)
            variants = {
                "old": old,
                "guarded": guard,
                "otherwise_old": guard if active else old,
                "otherwise_raw": guard if active else raw,
            }
            updates = (
                sleeve_halves(geo, labels)
                if a.sleeve_halves
                else bilateral(geo, labels, models)
            )
            for name, edits in updates.items():
                local = copy.deepcopy(labels)
                for edge, ratio in edits.items():
                    local[pair(*edge)][0][3] = ratio
                new, _ = guarded_proposal(
                    raw,
                    choices(raw, geo, local, models, 10, with_keys=True),
                    local,
                    True,
                )
                variants[name] = new
            for name in (
                updates
                if a.sleeve_halves
                else ("peer_geometry", "peer_prediction", "quieter_peer")
            ):
                variants.setdefault(name, guard)
            result = (
                {k: v for k, v in row.items() if k != "arms"}
                if row
                else {"kind": kind, "tip": tip}
            )
            result.update(active=bool(active), arms={})
            for name, q in variants.items():
                valid, _ = valid_seams(q, graph)
                err = np.linalg.norm(samples(q) - ref, axis=1)
                result["arms"][name] = {
                    "passed": seam in valid if seam else None,
                    "lost": len(before - valid),
                    "lost_original": len((before & cv) - valid),
                    "untouched": int((err[steady] > 1).sum()),
                    "mae": float(err.mean()),
                }
            rows.append(result)
        record_json(a.out / fname, {"id": base, "rows": rows})
    if len(protocol["ids"][: a.limit]) == len(protocol["ids"]):
        record_json(a.out / "summary.json", summarize(a.out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "inputs", "weights", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--named-model", type=Path)
    g.add_argument("--predictions", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--sleeve-halves", action="store_true")
    run(p.parse_args())
