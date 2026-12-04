"""Count distinguishable ungather edits and test a length update written at the authorized edit."""

import argparse
from copy import deepcopy
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np
from apply_sleeve_record import leaves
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


def run(a):
    plan = a.study / "protocol.json"
    fit = {
        int(x["rank"]): x for x in table(a.fit / "scores.csv") if x["method"] == "fit"
    }
    ruler = {int(x["rank"]): float(x["value"]) for x in table(a.ruler / "scores.csv")}
    match = [x for x in table(a.histories / "scores.csv") if x["mode"] == "plain"]
    if read(a.histories / "protocol.json")["fit"] != digest(
        a.fit / "scores.csv"
    ) or read(a.ruler / "protocol.json")["study"] != digest(plan):
        raise ValueError("Different observation cohort")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "study": digest(plan),
            "fit": digest(a.fit / "scores.csv"),
            "ruler": digest(a.ruler / "scores.csv"),
            "histories": digest(a.histories / "scores.csv"),
            "script": digest(Path(__file__)),
            "bits": [4, 6, 8],
        },
    )
    rows = []
    for c in match:
        n = int(c["rank"])
        path = a.out / f"r{n:03}.csv"
        if not path.exists():
            atomic_table(
                path, evaluate(a, n, read(plan)["roster"][n - 1], fit[n], ruler[n], c)
            )
        rows.extend(table(path))
    atomic_table(a.out / "scores.csv", rows)


def evaluate(a, n, entry, fit, ruler, match):
    gid = entry["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    p = folder / (folder.name + "_design_params.yaml")
    if digest(p) != entry["design"]:
        raise ValueError("Changed template")
    design = load_yaml(p)["design"]
    lo, hi = design["left"]["sleeve"]["length"]["range"]
    damaged = mixed_receipt(gid, tuple(leaf["range"] for leaf in leaves(design)))

    @cache
    def draw(v, qs):
        d = deepcopy(design)
        d["left"]["sleeve"]["length"]["v"] = v
        for leaf, q in zip(leaves(d), qs, strict=True):
            leaf["v"] = q
        return draft_design(gid, folder, d)

    true = float(fit["truth"])
    options = {
        true,
        float(fit["value"]),
        float(fit["sampled_plateau_lo"]),
        float(fit["sampled_plateau_hi"]),
    }
    options.update(true + x for x in (-0.1, -0.05, 0.05, 0.1))
    histories = [
        v
        for v in sorted(options)
        if lo <= v <= hi
        and solver_hash(draw(v, damaged)) == match["same_receipt_sha256"]
    ]
    if len(histories) != int(match["identical_count"]) or (
        min(histories),
        max(histories),
    ) != (float(match["low"]), float(match["high"])):
        raise ValueError("Exact collision set changed")

    @cache
    def geometry(v):
        doc = draw(v, (1.0, 1.0))
        pat = load_garmentcode(doc, derive_flip=False)
        return doc, topology(pat), samples(pat)

    @cache
    def errors(i, j):
        a, ta, xa = geometry(i)
        b, tb, xb = geometry(j)
        if ta != tb:
            raise ValueError("Incomparable flattening targets")
        return float(np.linalg.norm(xa - xb, axis=1).max()), world_error(a, b)

    count = 1
    for k in range(2, len(histories) + 1):
        if not any(
            all(max(errors(i, j)) > 6 for i, j in combinations(subset, 2))
            for subset in combinations(histories, k)
        ):
            break
        count = k
    rows = []
    for v in histories:
        methods = {"ruler": ruler, "fit": float(fit["value"])}
        for bits in (4, 6, 8):
            scale = 2**bits - 1
            index = round((v - lo) / (hi - lo) * scale)
            methods[f"length_{bits}bit"] = lo + index * (hi - lo) / scale
        for m, u in methods.items():
            flat, world = errors(v, u)
            rows.append(
                {
                    "rank": n,
                    "history_length": v,
                    "method": m,
                    "decoded_length": u,
                    "flat_mm": flat,
                    "world_mm": world,
                    "passed": int(max(flat, world) <= 3),
                    "packing_count": count,
                    "same_receipt_sha256": match["same_receipt_sha256"],
                }
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "study", "fit", "ruler", "histories", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
