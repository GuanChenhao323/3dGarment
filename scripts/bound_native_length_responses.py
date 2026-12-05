"""Bound the number of source messages for sixteen subintervals of one ambiguous receipt."""

import argparse
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy
from bound_ambiguous_native_histories import placed_separation
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_personalized_length_collision import canonical, observed_doc
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import score
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table


def minimum_cover(cover, size):
    # Every mask lists the target indices served by one public native action.
    full = (1 << size) - 1
    possibilities = {0: ()}
    for i, mask in enumerate(cover):
        for covered, path in list(possibilities.items()):
            key = covered | mask
            proposal = (*path, i)
            if key not in possibilities or len(proposal) < len(possibilities[key]):
                possibilities[key] = proposal
    return possibilities[full]


def run(a):
    if scipy.__version__ != "1.14.1":
        raise ValueError("Unexpected native edition")
    plan = a.cohort / "protocol.json"
    ledger = read(a.branch / "protocol.json")
    if ledger["cohort"] != digest(plan):
        raise ValueError("Changed cohort")
    rank = int(ledger["rank"])
    cases = [
        r
        for r in table(a.branch / "scores.csv")
        if r["method"] == "branch_query"
        and int(r["verified"]) == 3
        and (
            int(r["topology"])
            or max(float(r["repair_gap_mm"]), float(r["edit_gap_mm"])) > 6
        )
    ]
    if not cases:
        raise ValueError("No verified interval with incompatible actions")
    first = cases[0]
    low, high = float(first["low"]), float(first["high"])
    side, state = first["side"], first["receipt"]
    item = read(plan)["roster"][rank - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    path = folder / (folder.name + "_design_params.yaml")
    if digest(path) != item["design"]:
        raise ValueError("Changed public template")
    cfg = load_yaml(path)["design"]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "rank": rank,
            "side": side,
            "receipt": state,
            "branch_scores": digest(a.branch / "scores.csv"),
            "grid": "17 evenly spaced source lengths across the first exact conflicting interval",
            "criterion": "both native edits pass paper and placed checks with 3 mm tolerance",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    grid = np.linspace(low, high, 17)
    unique = {}
    targets = []
    lookup = []
    received = None
    for length in grid:
        doc = draft_design(gid, folder, settings(cfg, state, length))
        current = canonical(observed_doc(doc, True))
        if received is not None and current != received:
            raise ValueError("Different received observation on the registered grid")
        received = current
        pair = [
            draft_design(gid, folder, settings(cfg, key, length))
            for key in (side, "edit_" + side)
        ]
        key = tuple(
            hashlib.sha256(canonical(observed_doc(v, True)).encode()).digest()
            for v in pair
        )
        if key not in unique:
            unique[key] = len(targets)
            targets.append(pair)
        lookup.append(unique[key])
    count = len(targets)
    cover = [0] * count
    edges = set()
    for i, candidate in enumerate(targets):
        for j, required in enumerate(targets):
            distances = [
                placed_separation(u, v)
                for u, v in zip(candidate, required, strict=True)
            ]
            if any(d is None or d > 6 for d in distances):
                edges.add(tuple(sorted((i, j))))
            elif all(d <= 3 for d in distances):
                ok = [score(u, v) for u, v in zip(candidate, required, strict=True)]
                if all(
                    passed and placed is not None and placed <= 3
                    for passed, _, placed in ok
                ):
                    cover[i] |= 1 << j
    chosen = minimum_cover(cover, count)
    # One common output cannot serve two nodes joined by an incompatibility edge.
    clique = next(
        c
        for n in range(len(chosen), 0, -1)
        for c in combinations(range(count), n)
        if all(pair in edges for pair in combinations(c, 2))
    )
    rows = []
    for i, (length, target) in enumerate(zip(grid, lookup, strict=True)):
        message = next(
            k for k, source in enumerate(chosen) if cover[source] & (1 << target)
        )
        representative = chosen[message]
        grades = [
            score(u, v)
            for u, v in zip(targets[representative], targets[target], strict=True)
        ]
        rows.append(
            {
                "rank": rank,
                "receipt": state,
                "side": side,
                "index": i,
                "length": length,
                "response": target,
                "required_symbols_lower": len(clique),
                "native_symbols_upper": len(chosen),
                "message": message,
                "decoded_length": grid[lookup.index(representative)],
                "repair_mm": grades[0][2],
                "edit_mm": grades[1][2],
                "joint": int(
                    all(v[0] and v[2] is not None and v[2] <= 3 for v in grades)
                ),
            }
        )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "branch", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
