"""Run the same native repair and edit with evidence decoded from NeuralTailor."""

import argparse
from copy import deepcopy
from functools import cache
from pathlib import Path

import numpy as np
from audit_frozen_native_side_intents import SIDES
from calibrate_draped_sleeve_areas import select
from check_unilateral_source_collisions import replace_side
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from infer_missing_unilateral_amount_from_area import material
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_sleeve_material_repair import read as table
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative


def grade(a, n, item, measurement, library, baseline):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    sid = folder.name
    cfg = folder / (sid + "_design_params.yaml")
    if (
        digest(cfg) != item["design"]
        or digest(folder / (sid + "_sim.ply")) != measurement["surface"]
    ):
        raise ValueError("Different source geometry")
    sp = folder / (sid + "_specification.json")
    if library and (
        digest(sp) != library["source"] or library["pose"] != measurement["surface"]
    ):
        raise ValueError("Different original paper")
    src = read(sp)
    design = load_yaml(cfg)["design"]
    leaves = [v["sleeve"]["connect_ruffle"] for v in (design["left"], design)]
    declared = tuple(v["v"] for v in leaves)
    bounds = [v["range"] for v in leaves]
    for v in leaves:
        v["v"] = 1.0
    plain = (1.0, 1.0)

    @cache
    def draft(qs):
        d = deepcopy(design)
        for part, v in zip((d["left"], d), qs, strict=True):
            part["sleeve"]["connect_ruffle"]["v"] = v
        return draft_design(gid, folder, d)

    i = SIDES.index(item["side"])

    def future(qs, j):
        return tuple(
            min(bounds[j][1], q + 0.05) if k == j else q for k, q in enumerate(qs)
        )

    inc = replace_side(src, relative(src, draft(declared), draft(plain)), SIDES[i])
    target = relative(src, draft(declared), draft(future(declared, i)))
    segmented = (None, None)
    if library:
        grid = [
            [(q, None if panels is None else np.asarray(panels)) for q, panels in g]
            for g in library["grid"]
        ]
        segmented = select(grid, np.asarray(library["drape"]), (1.0, 1.0))
    else:
        grid = []
        for j, (_, hi) in enumerate(bounds):
            nodes = []
            for q in np.linspace(1.0, hi, 5):
                qs = tuple(float(q) if k == j else 1.0 for k in range(2))
                cut = relative(inc, draft(plain), draft(qs))
                nodes.append((float(q), None if cut is None else material(cut)))
            grid.append(nodes)
    plans = {
        "segmented_drape": segmented,
        "network_areas": (None, None),
        "network_ruler": (None, None),
    }
    keys = ("left_f", "left_b", "right_f", "right_b")
    if all(measurement["areas"].get(k, 0) > 0 for k in keys):
        plans["network_areas"] = select(
            grid, np.array([measurement["areas"][k] for k in keys]), (1.0, 1.0)
        )
    for label, area_by_panel in measurement.get("sampled_areas", {}).items():
        if set(area_by_panel) != set(keys):
            raise ValueError("Incomplete panel-area readout")
        values = np.asarray([area_by_panel[k] for k in keys])
        plans[label] = (
            select(grid, values, (1.0, 1.0)) if np.all(values > 0) else (None, None)
        )
    ratio = [measurement["ratios"].get(k) for k in ("l", "r")]
    if (
        all(v is not None and np.isfinite(v) and v > 0 for v in ratio)
        and abs(ratio[0] - ratio[1]) > 1e-12
    ):
        j = int(ratio[1] > ratio[0])
        plans["network_ruler"] = (j, float(np.clip(ratio[j], *bounds[j])))
    if "stemnet" in measurement:
        head = measurement["stemnet"]
        factors = head["factors"]
        labels = [None if q == 1.1 else int(q > 1.1) for q in factors]
        plans.update(stemnet_threshold=(None, None), stemnet_unilateral=(None, None))
        if all(head["sleeves"]) and np.isfinite(factors).all():

            def action(j):
                return j, float(np.clip(factors[j], *bounds[j]))

            if sorted(v for v in labels if v is not None) == [0, 1]:
                plans["stemnet_threshold"] = action(labels.index(1))
            if abs(factors[0] - factors[1]) > 1e-12:
                plans["stemnet_unilateral"] = action(int(factors[1] > factors[0]))
    rows = []
    for method, (side, q) in plans.items():
        fixed = edited = None
        if side is not None:
            qs = tuple(float(q) if k == side else 1.0 for k in range(2))
            fixed = relative(inc, draft(plain), draft(qs))
            if fixed is not None:
                edited = relative(fixed, draft(qs), draft(future(qs, side)))
        rp, ep = metric(fixed, src), metric(edited, target)
        chosen = SIDES[side] if side is not None else ""
        if method == "segmented_drape" and (
            chosen != baseline["selected"]
            or (chosen and abs(q - float(baseline["q"])) > 1e-9)
            or int(baseline["joint"]) != rp["full"] * ep["full"]
        ):
            raise ValueError("Segmented reference changed")
        rows.append(
            {
                "rank": n,
                "method": method,
                "returned": int(side is not None),
                "selected": chosen,
                "side_correct": int(side == i),
                "q": q,
                "repair": rp["full"],
                "edit": ep["full"],
                "joint": rp["full"] * ep["full"],
                "repair_mm": rp["sleeve_mm"],
                "edit_mm": ep["sleeve_mm"],
            }
        )
    return rows


def run(a):
    enrolled = a.enrollment / "protocol.json"
    roster = read(enrolled)["roster"]
    if read(a.network / "protocol.json")["enrollment"] != digest(enrolled) or read(
        a.calibrated / "protocol.json"
    )["enrollment"] != digest(enrolled):
        raise ValueError("Different independent cohort")
    refs = {
        int(r["rank"]): r
        for r in table(a.calibrated / "scores.csv")
        if r["method"] == "absolute"
    }
    if sorted(refs) != list(range(1, len(roster) + 1)):
        raise ValueError("Incomplete calibrated library")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "enrollment": digest(enrolled),
            "library": digest(a.calibrated / "scores.csv"),
            "network": digest(a.network / "measurements.csv"),
            "script": digest(Path(__file__)),
        },
    )
    rows = []
    for n, item in enumerate(roster, 1):
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            library = a.calibrated / f"r{n:03}_measurements.json"
            result = grade(
                a,
                n,
                item,
                read(a.network / f"r{n:03}.json"),
                read(library) if library.exists() else None,
                refs[n],
            )
            atomic_table(dest, result)
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "enrollment", "calibrated", "network", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
