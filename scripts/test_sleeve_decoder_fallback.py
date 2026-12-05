"""Use a neural sleeve estimate only where the graph contradicts the sent bilateral state."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_mixed_sleeve_query_budget import ARMS, index
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table


def run(a):
    plan = a.cohort / "protocol.json"
    for p in (a.geometry, a.residue, a.learned):
        if read(p / "protocol.json")["cohort"] != digest(plan):
            raise ValueError("Incompatible cohort")
    if read(a.learned / "protocol.json")["base"] != digest(
        a.residue / "scores.csv"
    ) or read(a.residue / "protocol.json")["geometry"] != digest(
        a.geometry / "scores.csv"
    ):
        raise ValueError("Different geometry or residue record")
    gr = index(table(a.geometry / "scores.csv"), "component_graph_mesh")
    baseline = index(table(a.residue / "scores.csv"), "modulo_graph")
    learned = index(table(a.learned / "scores.csv"), "stem_1000")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "inputs": [
                digest(p / "scores.csv") for p in (a.geometry, a.residue, a.learned)
            ],
            "methods": ["replace_both", "replace_side"],
            "code": digest(Path(__file__)),
        },
    )
    rows = []
    for n, item in enumerate(read(plan)["roster"], 1):
        path = a.out / f"r{n:03}.csv"
        if not path.exists():
            new = []
            for arm, damaged in zip(ARMS, ((1.0, 1.0), (1.5, 1.5)), strict=True):
                g = gr[n, arm]
                b, l = baseline[n, arm], learned[n, arm]
                if any(
                    r["source_mask"] != item["mask"] or int(r["bytes"]) != 1
                    for r in (b, l)
                ):
                    raise ValueError("Different source information")
                blocked = [
                    item["mask"] == "11"
                    and (g["returned"] == "0" or g["selected"][i] == "0")
                    for i in range(2)
                ]
                fields = ("left_q", "right_q")
                pairs = [tuple(float(r[k]) for k in fields) for r in (b, l)]
                actions = None
                for method, flags in (
                    ("replace_both", [any(blocked)] * 2),
                    ("replace_side", blocked),
                ):
                    pair = tuple(pairs[int(use)][i] for i, use in enumerate(flags))
                    if pair in pairs:
                        r = (b, l)[pairs.index(pair)]
                        rp, ep, rm, em = (
                            r[k] for k in ("repair", "edit", "repair_mm", "edit_mm")
                        )
                    else:
                        if actions is None:
                            actions = prepare_actions(a.data, item, damaged)
                        repair, edit = actions.grade(pair)
                        rp, ep, rm, em = (
                            repair["full"],
                            edit["full"],
                            repair["sleeve_mm"],
                            edit["sleeve_mm"],
                        )
                    new.append(
                        {
                            "rank": n,
                            "arm": arm,
                            "method": method,
                            "source_mask": item["mask"],
                            "neural_left": int(flags[0]),
                            "neural_right": int(flags[1]),
                            "bytes": 1,
                            "repair": rp,
                            "edit": ep,
                            "joint": int(rp) * int(ep),
                            "repair_mm": rm,
                            "edit_mm": em,
                        }
                    )
            atomic_table(path, new)
        rows.extend(table(path))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "geometry", "residue", "learned", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
