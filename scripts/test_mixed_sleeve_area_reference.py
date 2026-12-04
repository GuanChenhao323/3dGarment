"""Isolate the reference area used to fit the fixed sleeve likelihood."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from mixed_sleeve_area_likelihood import predict_side, residual_models
from prepare_recovered_drapes import record_json
from summarize_sleeve_material_repair import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table

ARMS = {"plain": (1.0, 1.0), "both_1.50": (1.5, 1.5)}


def calibration(old, new):
    keys = lambda rows: {(int(r["rank"]), r["half"]): r for r in rows}
    base, paper = keys(table(old)), keys(table(new))
    if len(base) != 32 or set(base) != set(paper):
        raise ValueError("Different development garments")
    rows = []
    for k, original in base.items():
        observed = paper[k]
        for field in original.keys() - {"rank", "half"}:
            if abs(float(original[field]) - float(observed[field])) > 1e-8:
                raise ValueError("Old mesh/deformation residual failed to reproduce")
        mapped = original.copy()
        for state in ("plain", "gathered"):
            mapped[state + "_drape_rest"] = observed[state + "_drape_paper"]
        rows.append(mapped)
    return residual_models(rows)["by_role"]


def run(a):
    model = calibration(a.original, a.paper)
    plan = a.cohort / "protocol.json"
    source = a.likelihood / "protocol.json"
    previous = read(source)
    if previous["cohort"] != digest(plan) or previous["calibration"] != digest(
        a.original
    ):
        raise ValueError("Unmatched original likelihood")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        dict(
            cohort=digest(plan),
            previous=digest(source),
            script=digest(Path(__file__)),
            calibration=digest(a.paper),
            reference="area enclosed by the original CAD panels",
        ),
    )
    results = []
    for n, item in enumerate(read(plan)["roster"], 1):
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            obs = read(a.likelihood / f"r{n:03}_measurements.json")["arms"]
            rows = []
            for arm, received in ARMS.items():
                sample = obs[arm]
                estimates = []
                for i, grid in enumerate(sample["grid"]):
                    side = slice(2 * i, 2 * i + 2)
                    nodes = [(q, None if x is None else x[side]) for q, x in grid]
                    estimates.append(predict_side(nodes, sample["areas"][side], model))
                qs, probs = zip(*estimates)
                if any(q is None for q in qs):
                    qs = None
                selected = "" if qs is None else "".join(str(int(q > 1)) for q in qs)
                fix, edit = prepare_actions(a.data, item, received).grade(qs)
                rows.append(
                    dict(
                        rank=n,
                        arm=arm,
                        method="by_role_cut_paper",
                        source_mask=item["mask"],
                        selected=selected,
                        returned=int(qs is not None),
                        exact=int(selected == item["mask"]),
                        repair=fix["full"],
                        edit=edit["full"],
                        joint=fix["full"] * edit["full"],
                        repair_mm=fix["sleeve_mm"],
                        edit_mm=edit["sleeve_mm"],
                        left_q=qs[0] if qs else None,
                        right_q=qs[1] if qs else None,
                        left_active=probs[0],
                        right_active=probs[1],
                    )
                )
            atomic_table(dest, rows)
        results.extend(table(dest))
    atomic_table(a.out / "scores.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cohort", "likelihood", "original", "paper", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
