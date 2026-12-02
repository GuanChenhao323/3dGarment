"""Reject unsupported sleeve actions using the full local surface distance field."""

import argparse
import csv
from pathlib import Path

import numpy as np
from check_cap_candidate_coverage import keys, read
from estimate_cap_fullness_from_surface import candidate_fields, estimate, field
from localize_sleeve_damage import digest
from score_cap_local_surfaces import case_geometry
from test_repeat_invariant_fullness import observations


def residual(row, column, rule):
    return row[column] / (row["scale_mm"] if rule == "normalized" else 1.0)


def run(a):
    a.references = a.root / "references"
    a.candidates = a.root / "candidates"
    a.infer_joins = True
    images = a.root / "images" / "summary.json"
    endpoint = a.root / "field_endpoints"
    interior = a.root / "field_interior_replay"
    groups = [read(p / "protocol.json") for p in (endpoint, interior)]
    if any(g["images"] != digest(images) for g in groups):
        raise ValueError("Changed image roster")
    all_ids, held = (g["cases"] for g in groups)
    if len(set(all_ids)) != 12 or len(set(held)) != 4 or not set(held) <= set(all_ids):
        raise ValueError("Different partition")
    views = read(images)
    rows = []
    for i, gid in enumerate(all_ids, 1):
        test = gid in held
        a.fields = interior if test else endpoint
        ratios = (1.0, 1.05, 1.1, 1.15, 1.2) if test else (1.0, 1.2)
        saved = read(a.fields / (gid.split("__")[-1] + ".json"))["predictions"]
        if set(saved) != keys(ratios):
            raise ValueError("Missing field controls")
        meshes, pts, sites, _, _ = case_geometry(a, gid, views[gid])
        bases = candidate_fields(meshes, pts, sites)
        native = {}
        if a.native_references:
            for lib, (probes, _, _) in bases.items():
                for repeat in (0, 1):
                    native[lib, repeat] = tuple(
                        field(probes, meshes[name + str(repeat)])
                        for name in ("plain", "gather")
                    )
        for ratio, obs, mesh in observations(a, gid, meshes, ratios):
            for lib, (probes, lo, hi) in bases.items():
                query = field(probes, mesh)
                actual = estimate(lo, hi, query)
                check = saved[f"{ratio:.2f}/{obs}/{lib}"]
                if (
                    actual["nearest"] != check["nearest"]
                    or abs(actual["projected"] - check["projected"]) > 1e-6
                ):
                    raise ValueError("Field mismatch")
                if a.native_references:
                    # The endpoint query can never be its own prototype.
                    lo, hi = native[lib, 1 - obs]
                    actual = estimate(lo, hi, query)
                scale = np.sqrt(np.mean((lo - hi) ** 2))
                if scale <= 0:
                    raise ValueError("Indistinct candidates")
                rows.append(
                    {
                        "design": i,
                        "test": int(test),
                        "ratio": ratio,
                        "observation": obs,
                        "candidate": lib,
                        "nearest": actual["nearest"],
                        "plain_mm": np.sqrt(np.mean((lo - query) ** 2)),
                        "gather_mm": np.sqrt(np.mean((hi - query) ** 2)),
                        "scale_mm": scale,
                    }
                )
    if len(rows) != 144:
        raise ValueError("Incomplete comparisons")
    for label in ("absolute", "normalized"):
        limits = {}
        for coef, key in [(1.0, "plain_mm"), (1.2, "gather_mm")]:
            limits[coef] = max(
                residual(r, key, label)
                for r in rows
                if not r["test"] and r["ratio"] == coef
            )
        for r in rows:
            if r["test"]:
                allowed = [
                    c
                    for c, k in [(1.0, "plain_mm"), (1.2, "gather_mm")]
                    if residual(r, k, label) <= limits[c]
                ]
                yield {
                    **r,
                    "rule": label,
                    "plain_limit": limits[1.0],
                    "gather_limit": limits[1.2],
                    "accepted": int(allowed == [r["nearest"]]),
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-references", action="store_true")
    for n in ("root", "config", "texture", "output"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    rows = list(run(a))
    with a.output.open("x", newline="") as stream:
        w = csv.DictWriter(stream, rows[0])
        w.writeheader()
        w.writerows(rows)
