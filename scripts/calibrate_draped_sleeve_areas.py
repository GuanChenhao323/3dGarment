"""Transfer fixed gathered/plain area scale factors to the separate test cohort."""

import argparse
from collections import defaultdict
from copy import deepcopy
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_frozen_native_side_intents import SIDES
from check_unilateral_source_collisions import replace_side
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from infer_missing_unilateral_amount_from_area import material, side_fit
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from rank_sleeve_repairs_by_material_area import mesh_at, observe
from register_paired_sleeve_bodies import load_yaml
from summarize_sleeve_material_repair import read as table
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative


def scales(rows):
    groups = defaultdict(dict)
    for r in rows:
        case = groups[r["rank"]]
        if r["half"] in case:
            raise ValueError("Repeated panel half")
        case[r["half"]] = [
            np.log(float(r[k])) for k in ("gathered_drape_rest", "plain_drape_rest")
        ]
    if len(groups) != 16 or any(set(g) != {"front", "back"} for g in groups.values()):
        raise ValueError("Different calibration cohort")
    means = np.array([np.mean(list(g.values()), axis=0) for g in groups.values()])
    by_role = np.exp(np.median(means, axis=0))
    common = float(np.exp(np.median(np.mean(means, axis=1))))
    return {
        "absolute": (1.0, 1.0),
        "global": (common, common),
        "role": tuple(map(float, by_role)),
    }


def select(grid, drape, scale):
    fits = []
    for side, nodes in enumerate(grid):
        factor = np.repeat(scale if side == 0 else scale[::-1], 2)
        fits.append(side_fit(nodes, drape / factor))
    if any(f is None for f in fits) or abs(fits[0][0] - fits[1][0]) < 1e-12:
        return None, None
    chosen = int(fits[1][0] < fits[0][0])
    return chosen, fits[chosen][1]


def evaluate(a, rank, item, old, factors, tmp):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    sid = folder.name
    cfg = folder / (sid + "_design_params.yaml")
    if digest(cfg) != item["design"]:
        raise ValueError("Template changed")
    original = read(folder / (sid + "_specification.json"))
    design = load_yaml(cfg)["design"]
    leaves = [d["sleeve"]["connect_ruffle"] for d in (design["left"], design)]
    declared = tuple(v["v"] for v in leaves)
    idx = SIDES.index(item["side"])
    if [q > 1 for q in declared] != [j == idx for j in range(2)]:
        raise ValueError("Changed unilateral declaration")
    highs = [v["range"][1] for v in leaves]
    plain = (1.0, 1.0)
    for leaf in leaves:
        leaf["v"] = 1.0

    @cache
    def draft(qs):
        d = deepcopy(design)
        for section, q in zip((d["left"], d), qs, strict=True):
            section["sleeve"]["connect_ruffle"]["v"] = q
        return draft_design(gid, folder, d)

    def amounts(i, q):
        return tuple(float(q) if j == i else 1.0 for j in range(2))

    def edit(doc, i, q):
        return (
            relative(
                doc, draft(amounts(i, q)), draft(amounts(i, min(highs[i], q + 0.05)))
            )
            if doc is not None
            else None
        )

    inc = replace_side(
        original, relative(original, draft(declared), draft(plain)), SIDES[idx]
    )

    def candidate(i, q):
        return relative(inc, draft(plain), draft(amounts(i, q)))

    target = edit(original, idx, declared[idx])
    resolution = simulation_settings(
        folder.parent / "dataset_properties_default_body.yaml"
    )["resolution_scale"]
    archive = {
        k: digest(folder / (sid + ext))
        for k, ext in (("box", "_boxmesh.ply"), ("pose", "_sim.ply"))
    }
    drape = observe(mesh_at(original, tmp, sid, resolution), folder, archive)["drape"]
    grid = []
    for i, hi in enumerate(highs):
        nodes = []
        for q in np.linspace(1.0, hi, 5):
            doc = candidate(i, float(q))
            nodes.append((float(q), material(doc) if doc is not None else None))
        grid.append(nodes)
    record_json(
        a.out / f"r{rank:03}_measurements.json",
        {
            "source": digest(folder / (sid + "_specification.json")),
            **archive,
            "drape": drape.tolist(),
            "grid": [
                [(q, None if panel is None else panel.tolist()) for q, panel in nodes]
                for nodes in grid
            ],
        },
    )
    rows = []
    for name, scale in factors.items():
        side, q = select(grid, drape, scale)
        fixed = candidate(side, q) if side is not None else None
        edited = edit(fixed, side, q) if fixed is not None else None
        rp, ep = metric(fixed, original), metric(edited, target)
        chosen = SIDES[side] if side is not None else ""
        if name == "absolute":
            if (
                chosen != old["selected"]
                or (chosen and abs(q - float(old["q"])) > 1e-9)
                or rp["full"] != int(old["repair"])
                or ep["full"] != int(old["edit"])
            ):
                raise ValueError("Raw surface action did not reproduce")
            for g, k in ((rp, "repair_mm"), (ep, "edit_mm")):
                if old[k] and abs(g["sleeve_mm"] - float(old[k])) > 1e-6:
                    raise ValueError("Flat repair or edit does not reproduce")
        rows.append(
            {
                "rank": rank,
                "method": name,
                "selected": chosen,
                "side_correct": int(side == idx),
                "q": q,
                "q_error": None if q is None else q - declared[idx],
                "repair": rp["full"],
                "edit": ep["full"],
                "joint": rp["full"] * ep["full"],
                "repair_mm": rp["sleeve_mm"],
                "edit_mm": ep["sleeve_mm"],
            }
        )
    return rows


def run(a):
    roster = read(a.enrollment / "protocol.json")["roster"]
    factors = scales(table(a.calibration))
    coverage = table(a.previous / "coverage.csv")
    if [int(r["rank"]) for r in coverage] != list(range(1, len(roster) + 1)):
        raise ValueError("Missing independent coverage")
    old = {
        int(r["rank"]): r
        for r in table(a.previous / "scores.csv")
        if r["method"] == "draped_panels"
    }
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "script": digest(Path(__file__)),
            "enrollment": digest(a.enrollment / "protocol.json"),
            "previous": digest(a.previous / "scores.csv"),
            "calibration": digest(a.calibration),
            "factors": {k: list(v) for k, v in factors.items()},
        },
    )
    records = []
    for n, item in enumerate(roster, 1):
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            if coverage[n - 1]["status"] == "scored":
                with TemporaryDirectory(dir=a.out) as td:
                    rows = evaluate(a, n, item, old[n], factors, Path(td))
            else:
                rows = [
                    {
                        "rank": n,
                        "method": m,
                        "selected": "",
                        "side_correct": 0,
                        "q": None,
                        "q_error": None,
                        "repair": 0,
                        "edit": 0,
                        "joint": 0,
                        "repair_mm": None,
                        "edit_mm": None,
                    }
                    for m in factors
                ]
            atomic_table(dest, rows)
        records.extend(table(dest))
    atomic_table(a.out / "scores.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "enrollment", "previous", "calibration", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
