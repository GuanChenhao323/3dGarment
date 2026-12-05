"""Challenge the public sleeve editor with author draws independent of the nominal length."""

import argparse
import hashlib
from pathlib import Path

import scipy
from assets.garment_programs import sleeves
from derive_native_length_plateau import SLEEVE_SOURCE, compatible_interval
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_personalized_length_collision import observation, query_witness
from refine_native_length_witness import predict_state
from register_paired_sleeve_bodies import load_yaml
from test_ambiguous_native_handoff import SIDES, score
from test_personalized_ambiguous_edits import designs, settings
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import pack_length_update, unpack_length_update


def author_length(gid, stratum, lo, hi):
    token = hashlib.sha256(
        f"independent-native-length-v1:{gid}:{stratum}".encode()
    ).digest()
    u = int.from_bytes(token[:6], "big") / 2**48
    fraction = 0.25 * u if stratum == "lower" else 0.25 + 0.75 * u
    return lo + fraction * (hi - lo)


def run(a):
    if scipy.__version__ != "1.14.1" or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE:
        raise ValueError("Changed native program")
    plan = a.cohort / "protocol.json"
    item = read(plan)["roster"][a.rank - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    path = folder / (folder.name + "_design_params.yaml")
    if digest(path) != item["design"]:
        raise ValueError("Changed template")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "rank": a.rank,
            "stratum": a.stratum,
            "selected": "ranks 2 and 3 of the initial external window",
            "author": "one fixed hash draw per garment in each of the bottom quartile and remaining three quartiles, independent of the nominal setting",
            "receiver": "known side and edition, unlabelled receipt, nominal template, body, and seed; no author draw, index or stratum",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    cfg = load_yaml(path)["design"]
    slot = cfg["left"]["sleeve"]["length"]
    lo, hi = slot["range"]
    authored = author_length(gid, a.stratum, lo, hi)
    ref = designs(gid, folder, cfg, authored)
    previous_guess = slot["v"] + (0.08 if slot["v"] < (lo + hi) / 2 else -0.08) * (
        hi - lo
    )
    reply = pack_length_update(authored, (lo, hi))
    decoded = unpack_length_update(reply, (lo, hi))
    rows = []
    for state in ("plain", "both"):
        rec = ref[state]
        inferred = predict_state(gid, folder, cfg, rec)
        fitted, sparse = observation(gid, folder, cfg, rec, inferred, True)
        interval, _ = compatible_interval(gid, folder, cfg, rec, inferred)
        for side in SIDES:
            simple_gap = query_witness(gid, folder, cfg, sparse, side)[0]
            prog_gap = query_witness(gid, folder, cfg, interval, side)[0]
            center = interval[1] if len(interval) == 3 else fitted
            checked = {}

            def grade(value, intended=side, cache=checked):
                if value not in cache:
                    endpoints = []
                    for key in (intended, "edit_" + intended):
                        doc = (
                            draft_design(gid, folder, settings(cfg, key, value))
                            if value is not None
                            else None
                        )
                        passed, _, dist = score(doc, ref[key])
                        endpoints.append(
                            (passed and dist is not None and dist <= 3, dist)
                        )
                    cache[value] = (
                        int(all(r[0] for r in endpoints)),
                        endpoints[0][1],
                        endpoints[1][1],
                    )
                return cache[value]

            branch_ask = prog_gap > 6 or fitted is None
            for method, value, ask in (
                ("nominal", slot["v"], False),
                ("previous_shift", previous_guess, False),
                ("fit", fitted, False),
                ("sparse", fitted, simple_gap > 6 or fitted is None),
                ("middle", center, False),
                ("branch_query", center, branch_ask),
                ("always_six_bits", None, True),
            ):
                joint, repair, edit = grade(decoded if ask else value)
                rows.append(
                    {
                        "rank": a.rank,
                        "stratum": a.stratum,
                        "length": authored,
                        "receipt": state,
                        "inferred": inferred,
                        "side": side,
                        "method": method,
                        "verified": len(interval),
                        "queried": int(ask),
                        "repair_placed_mm": repair,
                        "edit_placed_mm": edit,
                        "joint": joint,
                    }
                )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--stratum", choices=("lower", "upper"), required=True)
    run(p.parse_args())
