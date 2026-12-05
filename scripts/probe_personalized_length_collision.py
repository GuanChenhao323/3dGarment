"""Ask for a six-bit length only when equal receipt observations imply incompatible native actions."""

import argparse
import json
from pathlib import Path

import scipy
from bound_ambiguous_native_histories import placed_separation
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from infer_received_sleeve_length import fit_length
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from test_ambiguous_native_handoff import SIDES, score
from test_personalized_ambiguous_edits import designs, settings, truth
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import pack_length_update, unpack_length_update


def canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)


def observed_doc(doc, sort_stitches):
    if not sort_stitches:
        return doc
    pattern = dict(doc["pattern"])
    pattern["stitches"] = sorted(pattern["stitches"], key=canonical)
    return {**doc, "pattern": pattern}


def observation(gid, folder, cfg, receipt, state, sort_stitches):
    receipt = observed_doc(receipt, sort_stitches)
    start = settings(cfg, state, None)
    value, diag = fit_length(
        receipt, start, folder / (folder.name + "_body_measurements.yaml"), gid
    )
    if value is None:
        return None, []
    slot = cfg["left"]["sleeve"]["length"]
    probes = {
        value,
        diag["sampled_plateau_lo"],
        diag["sampled_plateau_hi"],
        slot["v"],
        *slot["range"],
    }
    accepted = []
    for v in sorted(probes):
        candidate = draft_design(gid, folder, settings(cfg, state, v))
        if canonical(observed_doc(candidate, sort_stitches)) == canonical(receipt):
            accepted.append(v)
    return value, accepted


def query_witness(gid, folder, cfg, accepted, side):
    biggest = (0.0, None, None, 0.0, 0.0, False)
    # A positive certificate needs only a pair. Use the two most distant verified lengths.
    if len(accepted) > 1:
        a, b = accepted[0], accepted[-1]
        result = []
        for stage in (side, "edit_" + side):
            docs = [draft_design(gid, folder, settings(cfg, stage, n)) for n in (a, b)]
            result.append(placed_separation(*docs))
        changed = any(v is None for v in result)
        biggest = (float("inf") if changed else max(result), a, b, *result, changed)
    return biggest


def run(a):
    if scipy.__version__ != "1.14.1":
        raise ValueError("Use the source edition for this identifiability control")
    plan = a.cohort / "protocol.json"
    item = read(plan)["roster"][a.rank - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Changed source")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "stitch_list_order": "sorted complete oriented entries"
            if a.sort_stitches
            else "native order",
            "code": digest(Path(__file__)),
            "rank": a.rank,
            "observation": "canonical whole native receipt with selected stitch-list order; source edition and gather side known; fit and its sampled plateau bounds plus public nominal and range endpoints",
            "query": "compare extreme verified compatible lengths at repair and semantic edit; request six-bit field if topology differs or a corresponding placed point is more than 6 mm apart, or no inverse fit; absence of witness is inconclusive",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    cfg = load_yaml(folder / (folder.name + "_design_params.yaml"))["design"]
    ref = truth(gid, folder)
    bounds = cfg["left"]["sleeve"]["length"]["range"]
    wire = pack_length_update(ref["private"], bounds)
    decoded = unpack_length_update(wire, bounds)
    quant = designs(gid, folder, cfg, decoded)
    rows = []
    for state in ("plain", "both"):
        chosen, accepted = observation(
            gid, folder, cfg, ref["cuts"][state], state, a.sort_stitches
        )
        fit = designs(gid, folder, cfg, chosen) if chosen is not None else None
        for side in SIDES:
            peak, a0, b0, rsep, esep, topology = query_witness(
                gid, folder, cfg, accepted, side
            )
            query = peak > 6 or chosen is None
            for method, library, asked in (
                ("fit", fit, False),
                ("always_six_bits", quant, True),
                ("witness_query", quant if query else fit, query),
            ):
                repair = side
                edit = "edit_" + side
                rp, _, r = score(
                    library[repair] if library else None, ref["cuts"][repair]
                )
                ep, _, e = score(library[edit] if library else None, ref["cuts"][edit])
                rows.append(
                    {
                        "rank": a.rank,
                        "receipt": state,
                        "side": side,
                        "method": method,
                        "queried": int(asked),
                        "extra_bytes": len(wire) if asked else 0,
                        "verified_lengths": len(accepted),
                        "min_length": a0,
                        "max_length": b0,
                        "topology_conflict": int(topology),
                        "repair_separation_mm": rsep,
                        "edit_separation_mm": esep,
                        "repair_placed_mm": r,
                        "edit_placed_mm": e,
                        "joint": int(
                            bool(
                                rp
                                and ep
                                and r is not None
                                and e is not None
                                and max(r, e) <= 3
                            )
                        ),
                    }
                )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--rank", type=int, default=1)
    p.add_argument(
        "--sort-stitches",
        action="store_true",
        help="Canonicalize the order of complete stitch entries for both inverse fitting and exact observation checks",
    )
    run(p.parse_args())
