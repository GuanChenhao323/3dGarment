"""Test whether disagreements in two proposed native edits locate missing source information."""

import argparse
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves
from summarize_sleeve_material_repair import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative
from test_unilateral_hidden_gather_amount import observed


def as_pair(row):
    if not int(row["returned"]):
        return None
    return float(row["left_q"]), float(row["right_q"])


def edited_pair(actions, qs):
    if qs is None:
        return None, None
    fixed = actions.candidate(qs)
    if fixed is None or qs == (1.0, 1.0):
        return fixed, fixed
    return fixed, relative(fixed, actions.draft(qs), actions.draft(actions.future(qs)))


def concordance(actions, a, b):
    if a is None or b is None:
        return False
    one, two = edited_pair(actions, a), edited_pair(actions, b)
    return all(
        x is not None
        and y is not None
        and metric(x, y)["full"]
        and metric(y, x)["full"]
        for x, y in zip(one, two)
    )


def run(a):
    p = a.cohort / "protocol.json"
    if read(a.exports / "protocol.json")["cohort"] != digest(p) or read(
        a.predictions / "protocol.json"
    )["enrollment"] != digest(p):
        raise ValueError("Unmatched cohort")
    current = table(a.exports / "scores.csv")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        dict(
            cohort=digest(p),
            geometry=digest(a.exports / "scores.csv"),
            published=digest(a.predictions / "measurements.csv"),
            code=digest(Path(__file__)),
            native=digest(Path(__file__).with_name("test_mixed_missing_gathers.py")),
            receiver=digest(
                Path(__file__).resolve().parents[1] / "sewable/core/sleeve_record.py"
            ),
            threshold=1.1,
            consulted="source fine flag and six-bit amount",
            distance="native grading in both directions after both operations",
        ),
    )
    all_rows = []
    for n, item in enumerate(read(p)["roster"], 1):
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            z = read(a.predictions / f"r{n:03}.json")["stemnet"]
            rows = []
            for arm, received in (("plain", (1.0, 1.0)), ("both_1.50", (1.5, 1.5))):
                actions = prepare_actions(a.data, item, received)
                subset = {
                    r["method"]: r
                    for r in current
                    if int(r["rank"]) == n and r["arm"] == arm
                }
                graph = as_pair(subset["component_graph_mesh"])
                centers = as_pair(subset["component_centers_mesh"])
                factors = z["factors"]
                head = (
                    tuple(
                        float(np.clip(q, *bounds)) if q > 1.1 else 1.0
                        for q, bounds in zip(factors, actions.bounds)
                    )
                    if all(z["sleeves"])
                    and all(np.isfinite(q) and q != 1.1 for q in factors)
                    else None
                )
                if graph is not None:
                    recorded = tuple(
                        int(subset["component_graph_mesh"][k])
                        for k in ("repair", "edit")
                    )
                    if tuple(r["full"] for r in actions.grade(graph)) != recorded:
                        raise ValueError("Different native graph action")
                # Both disagreement rules see only candidate outputs. Source evidence is charged on query.
                same_mask = (
                    graph is not None
                    and head is not None
                    and tuple(q > 1 for q in graph) == tuple(q > 1 for q in head)
                )
                accept_head = concordance(actions, graph, head)
                accept_centers = concordance(actions, graph, centers)
                ratios, flags = observed(actions.source, fine=True)
                packet = pack_sleeves(
                    "".join(str(int(i)) for i in flags), ratios, actions.bounds
                )
                decoded = unpack_sleeves(packet, actions.bounds)
                for method, ask in (
                    ("never", False),
                    ("always", True),
                    ("head_side_disagreement", not same_mask),
                    ("head_edit_disagreement", not accept_head),
                    ("centers_edit_disagreement", not accept_centers),
                ):
                    qs = decoded if ask else graph
                    rp, ep = actions.grade(qs)
                    selected = (
                        "" if qs is None else "".join(str(int(q > 1)) for q in qs)
                    )
                    rows.append(
                        dict(
                            rank=n,
                            arm=arm,
                            source_mask=item["mask"],
                            method=method,
                            query=int(ask),
                            bytes=len(packet) if ask else 0,
                            selected=selected,
                            exact=int(selected == item["mask"]),
                            repair=rp["full"],
                            edit=ep["full"],
                            joint=rp["full"] * ep["full"],
                            repair_mm=rp["sleeve_mm"],
                            edit_mm=ep["sleeve_mm"],
                        )
                    )
            atomic_table(dest, rows)
        all_rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "cohort", "exports", "predictions", "out"):
        p.add_argument(arg, type=Path)
    run(p.parse_args())
