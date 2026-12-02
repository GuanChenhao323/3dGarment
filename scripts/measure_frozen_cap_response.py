"""Compare changes in frozen sleeve declarations to known geometry-only perturbations."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from calibrate_seam_residuals import relations
from edit_matched_cap_intents import read
from grade_frozen_sleeve_profiles import interval
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from run_chunked_validation import verified_predictions
from trace_sparse_repairs import by_id
from transfer_sleeve_witnesses import cap_edges


def observe(row, text):
    obj = json.loads(row["geometry_text"])
    cap = cap_edges(obj)
    lengths = oriented_lengths(obj)
    try:
        pred = relations(text)
    except (ValueError, TypeError, KeyError, IndexError):
        pred = {}
    source = relations(row["messages"][-1]["content"][0]["text"])
    result = {}
    for half in ("f", "b"):
        if not cap:
            continue
        s, t = cap["right", half]
        edge = {"sleeve": list(s), "torso": list(t)}
        result[half] = (
            cap["right", half],
            lengths[s, t],
            interval(source, edge),
            interval(pred, edge),
        )
    return result


def gap(interval_, value):
    lo, hi = interval_
    return max(lo - value, value - hi, 0.0)


def run(a):
    a.output.mkdir(parents=True, exist_ok=True)
    inputs = {}
    predictions = {}
    protocols = {}
    file_hashes = {}
    for view in ("clean", "pert", "sparse"):
        root = a.validation / view
        b = read(root / "batch_protocol.json")
        path = Path(b["records"])
        if (
            digest(path) != b["records_sha256"]
            or len(b["ids"]) != 500
            or len(set(b["ids"])) != 500
        ):
            raise ValueError("Invalid frozen evaluation records")
        inputs[view] = by_id(path, 500)
        if list(inputs[view]) != b["ids"]:
            raise ValueError("Different inputs")
        predictions[view] = verified_predictions(root / "raw.jsonl", b["ids"])
        protocols[view] = b
        file_hashes[view] = dict(
            protocol=digest(root / "batch_protocol.json"),
            predictions=digest(root / "raw.jsonl"),
        )
    common = protocols["clean"]
    for b in protocols.values():
        if any(
            b[k] != common[k]
            for k in (
                "ids",
                "revision",
                "adapter_sha256",
                "adapter_config_sha256",
                "config_sha256",
            )
        ):
            raise ValueError("Different generator, decoding configuration or roster")
    rows = []
    denom = Counter()
    for rank, gid in enumerate(common["ids"], 1):
        input0 = inputs["clean"][gid]
        observed = {}
        for v, bank in inputs.items():
            q = bank[gid]
            if (
                q["images"] != input0["images"]
                or q["design_id"] != input0["design_id"]
                or q["messages"][-1] != input0["messages"][-1]
            ):
                raise ValueError(f"Changed supervision or camera at ordinal {rank}")
            observed[v] = observe(q, predictions[v][rank - 1]["text"])
        for v in ("pert", "sparse"):
            before, after = observed["clean"], observed[v]
            if not before or not after:
                denom[v + "_no_four_caps"] += 1
                continue
            for half in ("f", "b"):
                edge, (s0, t0), truth, (name0, iv0) = before[half]
                edge1, (s1, t1), truth1, (name1, iv1) = after[half]
                if edge != edge1 or truth != truth1 or truth[1] is None:
                    denom[v + "_unmatched_or_undeclared_seams"] += 1
                    continue
                if min(s0, t0, s1, t1) <= 0:
                    raise ValueError("Invalid cap measurement")
                change = (s1 / t1 - s0 / t0) * t0
                status = "unresolved"
                low = high = None
                if iv0 and iv1:
                    low, high = (iv1[0] - iv0[1]) * t0, (iv1[1] - iv0[0]) * t0
                    stable = gap((low, high), 0.0) <= 3.0
                    follows = gap((low, high), change) <= 3.0
                    status = {
                        (True, True): "both",
                        (True, False): "invariant_only",
                        (False, True): "geometry_only",
                        (False, False): "neither",
                    }[stable, follows]
                rows.append(
                    dict(
                        ordinal=rank,
                        half=half,
                        view=v,
                        truth=truth[0],
                        clean_op=name0,
                        damaged_op=name1,
                        geometry_delta_mm=change,
                        model_delta_lo_mm=low,
                        model_delta_hi_mm=high,
                        over3=int(abs(change) > 3.0),
                        response=status,
                    )
                )
    if not rows:
        raise ValueError("No matched sleeves")
    with (a.output / "response.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    record_json(
        a.output / "coverage.json",
        dict(roster=500, excluded=dict(denom), sources=file_hashes, rows=len(rows)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "output"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
