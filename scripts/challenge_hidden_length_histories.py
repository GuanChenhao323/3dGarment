"""Test whether distinct length histories with an identical receipt and record require different edits."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from apply_sleeve_record import encode, leaves
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from replay_native_gather_edits import topology
from score_repair_geometry import samples
from summarize_sleeve_material_repair import read as table
from test_hidden_sleeve_length import solver_hash
from test_native_sleeve_placement_deltas import world_error
from test_published_single_gather_edits import atomic_table
from test_sleeve_records_without_current_settings import mixed_receipt

from sewable.core.pattern import load_garmentcode


def compare(a, n, item, obs):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    pp = folder / (folder.name + "_design_params.yaml")
    if digest(pp) != item["design"]:
        raise ValueError("Different source history")
    d = load_yaml(pp)["design"]
    length = d["left"]["sleeve"]["length"]
    lo, hi = length["range"]
    true = float(obs["truth"])
    original = tuple(v["v"] for v in leaves(d))
    bounds = tuple(v["range"] for v in leaves(d))
    damaged = mixed_receipt(gid, bounds)

    def draw(v, qs):
        design = deepcopy(d)
        design["left"]["sleeve"]["length"]["v"] = v
        for leaf, q in zip(leaves(design), qs, strict=True):
            leaf["v"] = q
        return draft_design(gid, folder, design)

    packet = encode(draw(length["v"], original), d)
    probe = {
        true,
        float(obs["value"]),
        float(obs["sampled_plateau_lo"]),
        float(obs["sampled_plateau_hi"]),
    }
    probe.update(true + x for x in (-0.1, -0.05, 0.05, 0.1))
    ref = solver_hash(draw(true, damaged))
    equal = [
        v
        for v in sorted(probe)
        if lo <= v <= hi and solver_hash(draw(v, damaged)) == ref
    ]
    if not equal:
        raise ValueError("Cannot reproduce true receipt")
    novel = len(equal) > 1
    rows = []
    for name, qs in (
        ("restore", original),
        (
            "plus_005",
            tuple(
                min(hi, q + 0.05) if q > 1 else 1.0
                for q, (_, hi) in zip(original, bounds, strict=True)
            ),
        ),
        ("plain", (1.0, 1.0)),
        (
            "maximum",
            tuple(
                hi if q > 1 else 1.0
                for q, (_, hi) in zip(original, bounds, strict=True)
            ),
        ),
    ):
        paper = world = None
        if novel:
            p, q = (draw(x, qs) for x in (equal[0], equal[-1]))
            pa, pb = (load_garmentcode(x, derive_flip=False) for x in (p, q))
            if topology(pa) == topology(pb):
                paper = float(np.linalg.norm(samples(pa) - samples(pb), axis=1).max())
                world = world_error(p, q)
        rows.append(
            {
                "rank": n,
                "mode": name,
                "record_hex": packet.hex(),
                "probe_count": sum(lo <= x <= hi for x in probe),
                "identical_count": len(equal),
                "low": equal[0],
                "high": equal[-1],
                "same_receipt_sha256": ref,
                "flat_mm": paper,
                "world_mm": world,
                "world_lower_bound_mm": world / 2 if world is not None else None,
            }
        )
    return rows


def run(a):
    plan = a.study / "protocol.json"
    if read(a.fit / "protocol.json")["study"] != digest(plan):
        raise ValueError("Different fit cohort")
    rows = [
        x
        for x in table(a.fit / "scores.csv")
        if x["method"] == "fit" and float(x["absolute_length_error"]) > 0.01
    ]
    if [x["rank"] for x in rows] != ["9", "18"]:
        raise ValueError("Different diagnostic cases")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "study": digest(plan),
            "fit": digest(a.fit / "scores.csv"),
            "script": digest(Path(__file__)),
        },
    )
    result = []
    for x in rows:
        n = int(x["rank"])
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            atomic_table(dest, compare(a, n, read(plan)["roster"][n - 1], x))
        result.extend(table(dest))
    atomic_table(a.out / "scores.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "study", "fit", "out"):
        p.add_argument(arg, type=Path)
    run(p.parse_args())
