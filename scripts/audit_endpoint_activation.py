"""Explain silent repairs on counterbalanced program-declared gathers."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from calibrate_seam_residuals import lengths, relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from prepare_recovered_drapes import record_json
from sewable.check.seamline import seam_line_residual


def residual(k, ls, c):
    a, b = ls if tuple(c[1]) == k[0] else ls[::-1]
    return seam_line_residual(c[0], a, b, c[3] if len(c) > 3 else None)


def run(a):
    manifest = json.loads((a.inputs / "manifest.json").read_text())
    file = a.inputs / "inputs.jsonl"
    if hashlib.sha256(file.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("Input digest mismatch")
    all_ids = {e["id"] for e in manifest["records"]}
    data = selected_rows(file, None, all_ids)
    meta = {(e["base"], e["kind"], e["tip"]): e["id"] for e in manifest["records"]}
    if a.predictions:
        preds = selected_rows(a.predictions, None, all_ids)

        def predict(row):
            return preds[row["id"]]["text"]

    else:
        import torch
        import learn_named_seam_context as named

        torch.set_num_threads(1)
        state = torch.load(a.named_model, map_location="cpu", weights_only=True)
        proto = state["protocol"]
        net = named.IdentifierModel("named_edges", len(proto["vocabulary"]))
        net.load_state_dict(state["weights"])
        net.eval()

        def predict(row):
            with torch.inference_mode():
                return json.dumps(
                    {
                        "constraints": named.predict(
                            net, json.loads(row["geometry_text"]), proto["vocabulary"]
                        )
                    }
                )

    roster = json.loads((a.study / "protocol.json").read_text())["ids"]
    traces = []
    counts = Counter()
    for rid in roster:
        r = json.loads(
            (
                a.study / (hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json")
            ).read_text()
        )
        clean = data[meta[rid, "clean", "identity"]]
        original = lengths(clean)
        program = relations(clean["messages"][-1]["content"][0]["text"])
        for kind in ("seam_equal", "gather"):
            sides = [s for s in r["rows"] if s["kind"] == kind]
            if len(sides) != 2 or not all(s.get("failed") for s in sides):
                continue
            for s in sides:
                tip = s["tip"]
                k = pair(*s["pair"])
                row = data[meta[rid, kind, tip]]
                try:
                    cs = relations(predict(row)).get(k, [])
                except (ValueError, KeyError, IndexError, TypeError):
                    cs = []
                gt = program[k][0]
                record = {"base": rid, "tip": tip, "kind": kind, "pair": k}
                if len(cs) != 1:
                    status = "unavailable"
                else:
                    c = cs[0]
                    ec = residual(k, original[k], c)
                    ed = residual(k, lengths(row)[k], c)
                    correct = c[0] == gt[0] and (kind == "seam_equal" or c[1] == gt[1])
                    if not correct:
                        status = "incorrect_type_or_direction"
                    elif ed > 3:
                        status = "activated"
                    elif ec > 3:
                        status = "fits_damage_only"
                    else:
                        status = "fits_both_within_tolerance"
                    record.update(
                        estimated=c,
                        program=gt,
                        estimated_residual_clean_mm=ec,
                        estimated_residual_damaged_mm=ed,
                    )
                record["status"] = status
                counts[kind, tip, status] += 1
                traces.append(record)
    record_json(
        a.out,
        {
            "counts": {"|".join(k): v for k, v in sorted(counts.items())},
            "traces": traces,
            "input_sha256": manifest["sha256"],
            "predictor_sha256": hashlib.sha256(
                (a.predictions or a.named_model).read_bytes()
            ).hexdigest(),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "inputs", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--predictions", type=Path)
    g.add_argument("--named-model", type=Path)
    run(p.parse_args())
