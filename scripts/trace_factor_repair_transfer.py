"""Follow the same broken joins from numeric factor estimates to decoded repair."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(p.read_text())


def paired_ratio(groups):
    """Bootstrap whole designs, keeping every eligible join in each draw."""
    values = np.asarray(list(groups.values()), dtype=int)
    denom, gains, losses = values.sum(axis=0)
    idx = np.random.default_rng(323).integers(len(values), size=(4000, len(values)))
    draws = values[idx].sum(axis=1)
    draws = draws[draws[:, 0] > 0]
    return {
        "denominator": int(denom),
        "gains": int(gains),
        "losses": int(losses),
        "difference_pp": float(100 * (gains - losses) / denom) if denom else None,
        "ci95_pp": (
            (
                100
                * np.quantile((draws[:, 1] - draws[:, 2]) / draws[:, 0], [0.025, 0.975])
            ).tolist()
            if len(draws)
            else None
        ),
    }


def passed(r, estimate):
    return abs(r["short"] * (r["factor"] / estimate - 1)) <= 3


def run(a):
    from localize_sleeve_damage import digest
    from prepare_recovered_drapes import record_json

    factors = read(a.factors)
    gates = read(a.gates / "gates.json")
    registration = a.gates / "calibration.json"
    routing = read(registration)
    if factors["model"] != routing["model"] or gates["calibration"] != digest(
        registration
    ):
        raise ValueError("Different model or gate calibration")
    gate = {
        (r["id"], r["view"]): r["gate"]["other_seams"]
        > routing["cutoffs"]["other_seams"]
        for r in gates["rows"]
    }
    grouped = defaultdict(dict)
    for r in factors["rows"]:
        group = grouped[r["id"], r["view"]]
        if r["index"] in group:
            raise ValueError("Duplicate join")
        group[r["index"]] = r
    if (
        set(grouped) != set(gate)
        or len(grouped) != 442 * 3
        or any(set(gr) != set(range(4)) for gr in grouped.values())
    ):
        raise ValueError("Incomplete four-join paired test")
    arms = ("mixture", "mixture/other_seams_gate")
    outcomes = {}
    if a.repair:
        protocol = read(a.repair / "protocol.json")
        if protocol["limit"] is not None or protocol["gates"] != digest(
            a.gates / "gates.json"
        ):
            raise ValueError("Different CAD replay")
        summary = read(a.repair / "summary.json")
    for view in ("sparse", "broad"):
        numeric = {}
        cad = {}
        preserved = {}
        transitions = Counter()
        stages = defaultdict(Counter)
        bounds = Counter()
        counts = Counter()
        for (rid, v), rows in grouped.items():
            if v != view:
                continue
            choice = "outline" if gate[rid, v] else "mixture"
            if a.repair:
                stem = rid.split("__")[-1].split(":")[0]
                case = read(a.repair / (stem + "_" + view + ".json"))
                clean = read(a.repair / (stem + "_clean.json"))
                first, second = [case["arms"][m] for m in arms]
                if (
                    case["id"] != rid
                    or clean["id"] != rid
                    or first["selected"] != second["selected"]
                ):
                    raise ValueError("Unmatched cases or movement masks")
            broken = [r for r in rows.values() if r["broken"]]
            numeric[rid] = [len(broken), 0, 0]
            cad[rid] = [len(broken), 0, 0]
            for r in broken:
                old, new = [passed(r, r["estimate"][m]) for m in ("mixture", choice)]
                numeric[rid][1] += new and not old
                numeric[rid][2] += old and not new
                bounds["broken"] += 1
                bounds["in_interval"] += int(r["interval_can_pass"])
                if a.repair:
                    i = r["index"]
                    a0, a1 = i in first["recovered"], i in second["recovered"]
                    if (
                        abs(
                            case["side_factors"]["other_seams_gate"][i // 2]
                            - r["estimate"][choice]
                        )
                        > 1e-8
                    ):
                        raise ValueError("CAD and numeric estimates differ")
                    cad[rid][1] += a1 and not a0
                    cad[rid][2] += a0 and not a1
                    key = f"factor_{int(old)}{int(new)}_cad_{int(a0)}{int(a1)}"
                    transitions[key] += 1
                    if i not in second["selected"]:
                        stage = "outside_mask"
                    elif not case["active"]:
                        stage = "motion_gate_closed"
                    elif second["max_move_mm"] <= 1e-6:
                        stage = "selected_but_no_outline_motion"
                    else:
                        stage = "selected_and_outline_moved"
                    stages[key][stage] += 1
                    counts["old"] += a0
                    counts["new"] += a1
            if a.repair and broken:
                ok = []
                for arm in arms:
                    rec = case["arms"][arm]
                    harmed = any(
                        c["lost"] or c["untouched_over_1mm"]
                        for c in (clean["arms"][arm], rec)
                    )
                    ok.append(len(rec["recovered"]) == len(broken) and not harmed)
                preserved[rid] = [1, int(ok[1] and not ok[0]), int(ok[0] and not ok[1])]
        outcomes[view] = {"factor": paired_ratio(numeric), "interval": dict(bounds)}
        if a.repair:
            if [counts[k] for k in ("old", "new")] != [
                summary[m]["views"][view]["recovered"] for m in arms
            ]:
                raise ValueError("Repair counts do not reproduce the original study")
            outcomes[view].update(
                cad=paired_ratio(cad),
                complete_preserved=paired_ratio(preserved),
                transitions=dict(transitions),
                observed_stages={k: dict(v) for k, v in stages.items()},
            )
    record_json(
        a.out,
        {
            "factors": digest(a.factors),
            "gates": digest(a.gates / "gates.json"),
            "repair": digest(a.repair / "summary.json") if a.repair else None,
            "source": digest(Path(__file__)),
            "outcomes": outcomes,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("factors", "gates", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--repair", type=Path)
    run(p.parse_args())
