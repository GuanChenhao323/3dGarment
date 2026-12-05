"""Lower-bound extra source messages for crossed cubic histories with one identical input."""

import argparse
import hashlib
import itertools
from pathlib import Path

from audit_frozen_native_side_intents import SIDES
from bound_pattern_contour_distance import edge_bounds
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_blind_mixed_cap_repair import records
from test_crossed_cap_controls import change_balance
from test_equal_length_cap_station import describe, longitudinal, move
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table
from test_source_relative_sleeve_substitution import relative


def audit(a):
    plan = a.cohort / "protocol.json"
    if read(a.previous / "protocol.json")["cohort"] != digest(plan):
        raise ValueError("Crossed trial uses a different cohort")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "plan": digest(plan),
            "previous": digest(a.previous / "scores.csv"),
            "code": digest(Path(__file__)),
            "separation": "rigorous edge Hausdorff lower bound above 6 mm at repair or edit; both targets free of proper queried-panel crossings",
        },
    )
    sites = []
    pairs = []
    for n, item in enumerate(read(plan)["roster"], 1):
        if item["mask"] != "11":
            continue
        act = prepare_actions(a.data, item)
        source = act.source
        before, after = act.draft(act.declared), act.draft(act.future(act.declared))
        for side in SIDES:
            seed = hashlib.sha256(
                (item["gid"] + side + "/cap-station").encode()
            ).digest()
            dx = (1 if seed[0] & 1 else -1) * (
                0.055 + 0.075 * int.from_bytes(seed[1:3], "big") / 65535
            )
            m = longitudinal(source, side)
            normal = change_balance(source, side)
            docs = {
                "published": source,
                "longitudinal": move(source, side, m + dx),
                "normal": normal,
                "both": move(normal, side, m + dx) if normal is not None else None,
            }
            nodes = {}
            for name, d in docs.items():
                if d is None:
                    continue
                end = relative(d, before, after)
                initial = describe(d, side)
                target = describe(end, side) if end is not None else None
                if initial[1] == 0 and target is not None and target[1] == 0:
                    nodes[name] = (
                        records(d, act.bounds, act.declared)["shape_offset"],
                        initial[0],
                        target[0],
                    )
            incompatible = set()
            for i, j in itertools.combinations(nodes, 2):
                x, y = nodes[i], nodes[j]
                repair = edge_bounds(x[1], y[1], 0.025, 0)[0]
                edit = edge_bounds(x[2], y[2], 0.025, 0)[0]
                conflict = x[0] == y[0] and max(repair, edit) > 6
                if conflict:
                    incompatible.add(frozenset((i, j)))
                pairs.append(
                    {
                        "rank": n,
                        "side": side,
                        "source_a": i,
                        "source_b": j,
                        "same_prefix": int(x[0] == y[0]),
                        "repair_lower_mm": repair,
                        "edit_lower_mm": edit,
                        "conflict": int(conflict),
                    }
                )
            best = max(
                (
                    group
                    for size in range(1, len(nodes) + 1)
                    for group in itertools.combinations(nodes, size)
                    if all(
                        frozenset(p) in incompatible
                        for p in itertools.combinations(group, 2)
                    )
                ),
                key=len,
                default=(),
            )
            sites.append(
                {
                    "rank": n,
                    "side": side,
                    "admissible": len(nodes),
                    "clique": len(best),
                    "extra_fixed_bits_lower_bound": max(0, len(best) - 1).bit_length(),
                    "histories": "|".join(best),
                }
            )
    atomic_table(a.out / "sites.csv", sites)
    atomic_table(a.out / "pairs.csv", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "previous", "out"):
        p.add_argument(k, type=Path)
    audit(p.parse_args())
