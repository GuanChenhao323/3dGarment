"""Propose indistinguishable sleeve lengths from the native sleeve floor and cuff saturation."""

import argparse
import sys
from pathlib import Path

import scipy
from assets.garment_programs import sleeves
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_personalized_length_collision import canonical, observed_doc, query_witness
from refine_native_length_witness import predict_state
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import SIDES, score
from test_personalized_ambiguous_edits import settings, truth
from test_published_single_gather_edits import atomic_table

SLEEVE_SOURCE = "ca57e8d1783c21b75d88ae8cffa5afb5a34259dafef1e994a61f13a222c233d0"


def compatible_interval(gid, folder, cfg, receipt, state):
    """Read actual public drafting coefficients, then check candidate receipts field by field."""
    slot = cfg["left"]["sleeve"]["length"]
    lo, hi = slot["range"]
    coefficients = {}
    constructor = sleeves.SleevePanel.__init__.__code__

    def capture(frame, event, arg):
        if event == "return" and frame.f_code is constructor:
            scope = frame.f_locals
            name = scope["name"]
            if name in ("left_sleeve_f", "left_sleeve_b"):
                arm = scope["body"]["arm_length"]
                cuff = scope["design"]["cuff"]
                cap = cuff["cuff_len"]["v"] * arm if cuff["type"]["v"] else 0
                coefficients[name] = (
                    arm,
                    arm - scope["opening_length"],
                    scope["MIN_LENGTH"],
                    cap,
                )

    previous = sys.getprofile()
    try:
        sys.setprofile(capture)
        draft_design(gid, folder, settings(cfg, state, slot["v"]))
    finally:
        sys.setprofile(previous)
    if len(coefficients) != 2:
        return [], 1
    lower, upper = lo, hi
    for arm, available, floor, cap in coefficients.values():
        if min(arm, available, floor) <= 0 or cap < 0:
            return [], 1
        # The cuff is constant above its saturation threshold, and each sleeve
        # panel stays at its length floor below its respective threshold.
        lower = max(lower, cap / (0.7 * arm))
        upper = min(upper, (floor + cap) / available)
    margin = (hi - lo) * 1e-8
    if upper - lower <= 2 * margin:
        return [], 1
    values = [lower + margin, (lower + upper) / 2, upper - margin]
    expected = canonical(observed_doc(receipt, True))
    matches = [
        v
        for v in values
        if canonical(
            observed_doc(draft_design(gid, folder, settings(cfg, state, v)), True)
        )
        == expected
    ]
    return matches, 4


def run(a):
    if scipy.__version__ != "1.14.1" or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE:
        raise ValueError("Wrong native sleeve program")
    plan = a.cohort / "protocol.json"
    prev = read(a.baseline / "protocol.json")
    if (prev["cohort"], prev["rank"], prev["stitch_list_order"]) != (
        digest(plan),
        a.rank,
        "sorted complete oriented entries",
    ):
        raise ValueError("Wrong baseline")
    records = {
        (r["receipt"], r["side"], r["method"]): r
        for r in table(a.baseline / "scores.csv")
    }
    item = read(plan)["roster"][a.rank - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    path = folder / (folder.name + "_design_params.yaml")
    if digest(path) != item["design"]:
        raise ValueError("Changed source")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sleeve_source": SLEEVE_SOURCE,
            "cohort": digest(plan),
            "baseline": digest(a.baseline / "scores.csv"),
            "rank": a.rank,
            "proposal": "observe available arm spans and sleeve minimum in the public compiler; intersect both floor branches and the cuff saturation branch; verify both inset endpoints and midpoint as whole receipts",
            "policy": "ask on an incompatible pair, else use verified middle when available, otherwise frozen receipt fit; use the recorded receiver missing-fit fallback",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    cfg = load_yaml(path)["design"]
    ref = truth(gid, folder)
    rows = []
    for label in ("plain", "both"):
        receipt = ref["cuts"][label]
        state = predict_state(gid, folder, cfg, receipt)
        if state != label:
            raise ValueError("Cached baseline used a different receipt state")
        matches, drafts = compatible_interval(gid, folder, cfg, receipt, state)
        for side in SIDES:
            base = records[label, side, "fit"]
            peak, low, high, rsep, esep, different = query_witness(
                gid, folder, cfg, matches, side
            )
            # The frozen receiver asks with zero exact candidates only when its fit is absent.
            sparse = records[label, side, "witness_query"]
            fallback = sparse["queried"] == "1" and sparse["verified_lengths"] == "0"
            asked = peak > 6 or fallback
            midpoint = None
            if len(matches) == 3:
                grades = []
                for key in (side, "edit_" + side):
                    doc = draft_design(gid, folder, settings(cfg, key, matches[1]))
                    ok, _, dist = score(doc, ref["cuts"][key])
                    grades.append((ok and dist is not None and dist <= 3, dist))
                midpoint = (int(all(z[0] for z in grades)), grades[0][1], grades[1][1])
            for method in ("middle_only", "branch_query"):
                use_reply = method == "branch_query" and asked
                res = records[label, side, "always_six_bits"] if use_reply else base
                joint, r, e = (
                    res["joint"],
                    res["repair_placed_mm"],
                    res["edit_placed_mm"],
                )
                if not use_reply and midpoint is not None:
                    joint, r, e = midpoint
                rows.append(
                    {
                        "rank": a.rank,
                        "receipt": label,
                        "side": side,
                        "method": method,
                        "proposal_drafts": drafts,
                        "verified": len(matches),
                        "low": low,
                        "high": high,
                        "topology": int(different),
                        "repair_gap_mm": rsep,
                        "edit_gap_mm": esep,
                        "queried": int(use_reply),
                        "repair_placed_mm": r,
                        "edit_placed_mm": e,
                        "joint": joint,
                    }
                )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "baseline", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--rank", type=int, required=True)
    run(p.parse_args())
