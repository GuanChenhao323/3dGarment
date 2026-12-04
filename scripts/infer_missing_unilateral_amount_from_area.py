"""Recover side and amount of a removed gather from four panel areas without source fullness."""

import argparse
import itertools
from copy import deepcopy
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_frozen_native_side_intents import SIDES, samples
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from identify_equal_length_caps_from_surface import cut_area
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from rank_sleeve_repairs_by_material_area import NAMES, mesh_at, observe
from register_paired_sleeve_bodies import load_yaml
from summarize_complete_published_frozen import read as table
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative

from sewable.core.pattern import load_garmentcode


def material(doc):
    panels = load_garmentcode(doc).panels
    return np.array([cut_area(panels[key]) for key in NAMES])


def side_fit(nodes, obs):
    best = None
    for (qa, aa), (qb, ab) in itertools.pairwise(nodes):
        if aa is None or ab is None:
            continue
        left = np.log(aa)
        step = np.log(ab) - left
        diff = np.log(obs) - left
        norm = float(step @ step)
        t = float(np.clip((diff @ step) / norm, 0, 1)) if norm > 1e-15 else 0
        loss = float(np.sum((diff - t * step) ** 2))
        candidate = (loss, qa + (qb - qa) * t)
        if best is None or candidate < best:
            best = candidate
    return best


def evaluate(a, n, gid, meta, case, bank, tmp):
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    cfg = folder / (sid + "_design_params.yaml")
    spec = folder / (sid + "_specification.json")
    if (
        digest(spec) != case["source_digest"]
        or digest(cfg) != case["design_digest"]
        or meta["source"] != digest(spec)
    ):
        raise ValueError("Source or template changed")
    src = read(spec)
    base = load_yaml(cfg)["design"]

    def leaves(d):
        return [section["sleeve"]["connect_ruffle"] for section in (d["left"], d)]

    declared = tuple(v["v"] for v in leaves(base))
    truth = tuple(int(q > 1) for q in declared)
    idx = truth.index(1)
    if sum(truth) != 1 or case["source"] != "".join(map(str, truth)):
        raise ValueError("Incorrect enrollment")
    limits = [v["range"] for v in leaves(base)]
    for leaf in leaves(base):
        leaf["v"] = 1.0
    inc = read(a.edits / f"r{n:03}_{SIDES[idx]}.json")

    @cache
    def draft(qs):
        d = deepcopy(base)
        for leaf, q in zip(leaves(d), qs, strict=True):
            leaf["v"] = q
        return draft_design(gid, folder, d)

    def values(side, q):
        return (q, 1.0) if side == 0 else (1.0, q)

    def candidate(side, q):
        return relative(inc, draft((1.0, 1.0)), draft(values(side, q)))

    def edit(doc, side, q):
        return (
            relative(
                doc,
                draft(values(side, q)),
                draft(values(side, min(limits[side][1], q + 0.05))),
            )
            if doc is not None
            else None
        )

    target = edit(src, idx, declared[idx])
    scale = simulation_settings(folder.parent / "dataset_properties_default_body.yaml")[
        "resolution_scale"
    ]
    drape = observe(mesh_at(src, tmp, sid, scale), folder, meta)["drape"]
    grids = []
    for side, (_, hi) in enumerate(limits):
        nodes = []
        for q in np.linspace(1.0, hi, 5):
            doc = candidate(side, float(q))
            nodes.append((float(q), material(doc) if doc is not None else None))
        grids.append(nodes)
    options = [("registered", idx, declared[idx]), ("received_plain", None, None)]
    def paired_areas(areas):
        # Left/right ratios pair the homologous front and back panels.
        return areas[:2] / areas[2:]

    observations = [("archived_contour", material(src)), ("draped_panels", drape)]
    trials = [(method, obs, grids) for method, obs in observations]
    if a.paired_strain:
        paired_grids = [
            [(q, paired_areas(areas) if areas is not None else None) for q, areas in nodes]
            for nodes in grids
        ]
        trials.extend(
            (method + "_ratio", paired_areas(obs), paired_grids)
            for method, obs in observations
        )
    for method, obs, hypotheses in trials:
        fits = [side_fit(nodes, obs) for nodes in hypotheses]
        if any(x is None for x in fits) or abs(fits[0][0] - fits[1][0]) < 1e-12:
            options.append((method, None, None))
        else:
            side = int(fits[1][0] < fits[0][0])
            options.append((method, side, fits[side][1]))
    out = []
    for m, side, q in options:
        fixed = (
            candidate(side, q)
            if side is not None
            else (inc if m == "received_plain" else None)
        )
        edited = edit(fixed, side, q) if side is not None else fixed
        rp, ep = metric(fixed, src), metric(edited, target)
        if m == "registered" and (rp["full"], ep["full"]) != (
            int(bank["repair"]),
            int(bank["edit"]),
        ):
            raise ValueError("Control failed to reproduce registered repair")
        out.append(
            {
                "rank": n,
                "source_side": SIDES[idx],
                "method": m,
                "selected": SIDES[side] if side is not None else "",
                "q": q,
                "source_q": declared[idx],
                "side_correct": int(side == idx),
                "repair": rp["full"],
                "edit": ep["full"],
                "joint": rp["full"] * ep["full"],
                "repair_mm": rp["sleeve_mm"],
                "edit_mm": ep["sleeve_mm"],
            }
        )
    return out


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    src = read(a.edits / "protocol.json")
    reg = read(a.surfaces / "protocol.json")
    original, records = samples(a.clean)
    if src["adapter_sha256"] != original["adapter_sha256"] or reg["edits"] != digest(
        a.edits / "protocol.json"
    ):
        raise ValueError("Changed original sources")
    ranks = sorted(reg["ranks"])
    if a.first:
        ranks = ranks[:1]
    bank = {
        (int(r["rank"]), r["damage"], r["mask"]): r
        for r in table(a.edits / "damage_action_bank.csv")
    }
    record_json(
        a.out / "protocol.json",
        {
            "script": digest(Path(__file__)),
            "edits": digest(a.edits / "protocol.json"),
            "surfaces": digest(a.surfaces / "protocol.json"),
            "ranks": ranks,
            "paired_strain": a.paired_strain,
        },
    )
    result = []
    for n in ranks:
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            c = src["cases"][f"r{n:03}_left"]
            side = SIDES[c["source"].index("1")]
            with TemporaryDirectory(dir=a.out) as td:
                rows = evaluate(
                    a,
                    n,
                    list(records)[n - 1],
                    reg["materials"][str(n)],
                    c,
                    bank[n, side, c["source"]],
                    Path(td),
                )
                atomic_table(dest, rows)
        result.extend(table(dest))
    atomic_table(a.out / "scores.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clean", "dataset", "edits", "surfaces", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--paired-strain", action="store_true")
    run(p.parse_args())
