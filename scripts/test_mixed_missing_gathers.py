"""Remove all existing gathers, then infer both side states and amounts without a unilateral prior."""

import argparse
from copy import deepcopy
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from audit_frozen_native_side_intents import SIDES
from calibrate_draped_sleeve_areas import select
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


def infer(grid, obs, threshold):
    if obs is None:
        return None
    result = []
    for i, nodes in enumerate(grid):
        sl = slice(2 * i, 2 * i + 2)
        local = [(q, areas[sl] if areas is not None else None) for q, areas in nodes]
        fit = side_fit(local, obs[sl])
        if local[0][1] is None or fit is None:
            return None
        outside = max(abs(np.log(obs[sl] / local[0][1]))) > threshold
        result.append(fit[1] if outside and fit[1] > 1 + 1e-10 else 1.0)
    return tuple(result)


def prepare_actions(data, item, received=(1.0, 1.0)):
    gid = item["gid"]
    folder = data.joinpath(*gid.split("__"))
    sid = folder.name
    cfg = folder / (sid + "_design_params.yaml")
    sp = folder / (sid + "_specification.json")
    if digest(cfg) != item["design"]:
        raise ValueError("Changed test template")
    src = read(sp)
    design = load_yaml(cfg)["design"]
    leaves = [d["sleeve"]["connect_ruffle"] for d in (design["left"], design)]
    declared = tuple(x["v"] for x in leaves)
    highs = [x["range"][1] for x in leaves]
    mask = "".join(str(int(v > 1)) for v in declared)
    if mask != item["mask"] or not design["left"]["enable_asym"]["v"]:
        raise ValueError("Changed independent left/right parameters")
    for leaf in leaves:
        leaf["v"] = 1.0
    plain = (1.0, 1.0)

    @cache
    def draft(qs):
        d = deepcopy(design)
        for section, q in zip((d["left"], d), qs, strict=True):
            section["sleeve"]["connect_ruffle"]["v"] = q
        return draft_design(gid, folder, d)

    def future(qs):
        return tuple(
            min(hi, q + 0.05) if q > 1 else 1.0 for hi, q in zip(highs, qs, strict=True)
        )

    target = (
        relative(src, draft(declared), draft(future(declared))) if mask != "00" else src
    )
    if any(
        not lo <= q <= hi
        for (lo, hi), q in zip((v["range"] for v in leaves), received, strict=True)
    ):
        raise ValueError("Received sleeve amount outside template bounds")
    inc = src
    if received != declared:
        damaged = relative(src, draft(declared), draft(received))
        for i, side in enumerate(SIDES):
            if declared[i] != received[i]:
                inc = (
                    replace_side(inc, damaged, side)
                    if inc is not None and damaged is not None
                    else None
                )

    def candidate(qs):
        return (
            relative(inc, draft(received), draft(qs))
            if inc is not None and qs != received
            else inc
        )

    @cache
    def grade(qs):
        fixed = candidate(qs) if qs is not None else None
        edited = (
            relative(fixed, draft(qs), draft(future(qs)))
            if fixed is not None and qs != plain
            else fixed
        )
        return metric(fixed, src), metric(edited, target)

    return SimpleNamespace(
        source=src,
        bounds=tuple(tuple(v["range"]) for v in leaves),
        declared=declared,
        incoming=inc,
        target=target,
        grade=grade,
        candidate=candidate,
        draft=draft,
        future=future,
    )


def evaluate(a, n, item, common, threshold, tmp):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    sid = folder.name
    sp = folder / (sid + "_specification.json")
    actions = prepare_actions(a.data, item)
    src, inc, target = actions.source, actions.incoming, actions.target
    declared, mask, plain = actions.declared, item["mask"], (1.0, 1.0)
    highs = [b[1] for b in actions.bounds]
    candidate = actions.candidate
    area = material(src)
    obs = None
    grid = []
    cached = (
        a.library / f"r{common[gid]:03}_measurements.json" if gid in common else None
    )
    status = "registered"
    if cached and cached.exists():
        old = read(cached)
        if (
            old["source"] != digest(sp)
            or old["pose"] != digest(folder / (sid + "_sim.ply"))
            or old["box"] != digest(folder / (sid + "_boxmesh.ply"))
        ):
            raise ValueError("Cached observations refer to another garment")
        grid = [
            [(q, None if v is None else np.array(v)) for q, v in nodes]
            for nodes in old["grid"]
        ]
        obs = np.array(old["drape"])
    else:
        if inc is None or target is None:
            status = "native_action_unavailable"
        else:
            for i, hi in enumerate(highs):
                nodes = []
                for q in np.linspace(1.0, hi, 5):
                    qs = tuple(float(q) if j == i else 1.0 for j in range(2))
                    doc = candidate(qs)
                    nodes.append((float(q), None if doc is None else material(doc)))
                grid.append(nodes)
            needed = {
                k: folder / (sid + suffix)
                for k, suffix in (("pose", "_sim.ply"), ("box", "_boxmesh.ply"))
            }
            if all(v.is_file() for v in needed.values()):
                scale = simulation_settings(
                    folder.parent / "dataset_properties_default_body.yaml"
                )["resolution_scale"]
                try:
                    obs = observe(
                        mesh_at(src, tmp, sid, scale),
                        folder,
                        {k: digest(p) for k, p in needed.items()},
                    )["drape"]
                except ValueError as e:
                    if not str(e).startswith("Previously matched sleeve patch failed:"):
                        raise
                    status = "registration_unavailable"
            else:
                status = "surface_unavailable"
    forced = None
    if obs is not None:
        i, q = select(grid, obs, (1.0, 1.0))
        if i is not None:
            forced = tuple(q if k == i else 1.0 for k in range(2))
    methods = {
        "registered": declared,
        "received_plain": plain,
        "forced_unilateral": forced,
    }
    for label, observed in (("drape", obs), ("flat", area)):
        for name, t in (("continuous", 0.0), ("plain_tolerance", threshold)):
            methods[label + "_" + name] = infer(grid, observed, t) if grid else None
    rows = []
    for name, qs in methods.items():
        pred = "" if qs is None else "".join(str(int(v > 1.0)) for v in qs)
        rp, ep = actions.grade(qs)
        rows.append(
            {
                "rank": n,
                "mask": mask,
                "status": status,
                "method": name,
                "selected": pred,
                "side_exact": int(pred == mask),
                "false_gathers": sum(x == "1" and y == "0" for x, y in zip(pred, mask)),
                "missed_gathers": sum(
                    x == "0" and y == "1" for x, y in zip(pred, mask)
                ),
                "repair": rp["full"],
                "edit": ep["full"],
                "joint": rp["full"] * ep["full"],
                "left_q": None if qs is None else qs[0],
                "right_q": None if qs is None else qs[1],
                "repair_mm": rp["sleeve_mm"],
                "edit_mm": ep["sleeve_mm"],
            }
        )
    return rows


def run(a):
    cohort = read(a.enrollment / "protocol.json")
    previous = read(a.unilateral / "protocol.json")
    if cohort["manifests"] != previous["manifests"]:
        raise ValueError("Different cohort split")
    common = {r["gid"]: i for i, r in enumerate(previous["roster"], 1)}
    calibration = table(a.calibration)
    if len(calibration) != 32 or len({r["rank"] for r in calibration}) != 16:
        raise ValueError("Changed plain controls")
    threshold = max(abs(np.log(float(r["plain_drape_rest"]))) for r in calibration)
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "enrollment": digest(a.enrollment / "protocol.json"),
            "unilateral": digest(a.unilateral / "protocol.json"),
            "calibration": digest(a.calibration),
            "script": digest(Path(__file__)),
            "plain_tolerance": float(threshold),
            "pilot": a.first,
        },
    )
    rows = []
    for i, item in enumerate(cohort["roster"][:1] if a.first else cohort["roster"], 1):
        dest = a.out / f"r{i:03}.csv"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as tmp:
                result = evaluate(a, i, item, common, threshold, Path(tmp))
            atomic_table(dest, result)
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "enrollment", "unilateral", "library", "calibration", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--first", action="store_true")
    run(p.parse_args())
