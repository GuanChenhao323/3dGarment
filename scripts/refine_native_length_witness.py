"""Look for a second indistinguishable sleeve length near an exactly compatible draft."""

import argparse
from pathlib import Path

import numpy as np
import scipy
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_personalized_length_collision import (
    canonical,
    observation,
    observed_doc,
    query_witness,
)
from register_paired_sleeve_bodies import load_yaml
from test_ambiguous_native_handoff import SIDES, ratio, score
from test_personalized_ambiguous_edits import settings, truth
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import pack_length_update, unpack_length_update


def extend_compatible(gid, folder, config, receipt, state, accepted):
    """Bracket extensions using only actual exact native matches, independently per side."""
    if not accepted:
        return [], 0
    slot = config["left"]["sleeve"]["length"]
    lo, hi = slot["range"]
    delta = (hi - lo) / 1024
    expected = canonical(observed_doc(receipt, True))
    checked = dict.fromkeys(accepted, True)

    def matches(value):
        if value not in checked:
            doc = draft_design(gid, folder, settings(config, state, value))
            checked[value] = canonical(observed_doc(doc, True)) == expected
        return checked[value]

    for start, bound in ((min(accepted), lo), (max(accepted), hi)):
        if start == bound:
            continue
        neighbor = start + np.sign(bound - start) * min(delta, abs(bound - start))
        if not matches(neighbor) or matches(bound):
            continue
        inside, outside = neighbor, bound
        for _ in range(5):
            mid = (inside + outside) / 2
            if matches(mid):
                inside = mid
            else:
                outside = mid
    return sorted(v for v, match in checked.items() if match), len(checked) - len(
        set(accepted)
    )


def predict_state(gid, folder, config, receipt):
    length = config["left"]["sleeve"]["length"]["v"]
    measured = ratio(receipt)
    return min(
        ("plain", "both"),
        key=lambda key: np.linalg.norm(
            ratio(draft_design(gid, folder, settings(config, key, length))) - measured
        ),
    )


def run(a):
    if scipy.__version__ != "1.14.1":
        raise ValueError("This handoff uses the registered source edition")
    plan = a.cohort / "protocol.json"
    item = read(plan)["roster"][a.rank - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    cfg_file = folder / (folder.name + "_design_params.yaml")
    if digest(cfg_file) != item["design"]:
        raise ValueError("Changed source design")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "rank": a.rank,
            "inputs": "public nominal template and seed, body, source edition, received native cut and intended side",
            "state": "nearest nominal endpoint by two log sleeve-to-armhole length ratios",
            "refinement": "step range/1024 from each compatible extreme toward the respective bound; with an exact neighbor bracket with five midpoint tests",
            "query": "two verified compatible lengths require incompatible repair or edit, or missing fit",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    cfg = load_yaml(cfg_file)["design"]
    ref = truth(gid, folder)
    slot = cfg["left"]["sleeve"]["length"]
    reply = pack_length_update(ref["private"], slot["range"])
    decoded = unpack_length_update(reply, slot["range"])
    rows = []
    for label in ("plain", "both"):
        received = ref["cuts"][label]
        state = predict_state(gid, folder, cfg, received)
        fit, sparse = observation(gid, folder, cfg, received, state, True)
        dense, probes = extend_compatible(gid, folder, cfg, received, state, sparse)
        for side in SIDES:
            cache = {}
            for method, accepted in (("sparse", sparse), ("refined", dense)):
                peak, low, high, rsep, esep, topology = query_witness(
                    gid, folder, cfg, accepted, side
                )
                query = peak > 6 or fit is None
                value = decoded if query else fit
                if value not in cache:
                    grades = []
                    for key in (side, "edit_" + side):
                        doc = draft_design(gid, folder, settings(cfg, key, value))
                        passed, _, placed = score(doc, ref["cuts"][key])
                        grades.append(
                            (
                                bool(passed and placed is not None and placed <= 3),
                                placed,
                            )
                        )
                    cache[value] = grades
                repair, edit = cache[value]
                rows.append(
                    {
                        "rank": a.rank,
                        "receipt": label,
                        "inferred": state,
                        "side": side,
                        "method": method,
                        "added_probes": probes if method == "refined" else 0,
                        "verified": len(accepted),
                        "low": low,
                        "high": high,
                        "topology": int(topology),
                        "repair_gap_mm": rsep,
                        "edit_gap_mm": esep,
                        "queried": int(query),
                        "extra_bytes": len(reply) if query else 0,
                        "repair_placed_mm": repair[1],
                        "edit_placed_mm": edit[1],
                        "joint": int(repair[0] and edit[0]),
                    }
                )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--rank", type=int, required=True)
    run(p.parse_args())
