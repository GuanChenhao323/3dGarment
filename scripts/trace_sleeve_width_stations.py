"""Separate material deformation from landmark movement on the six selected sleeve drapes."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from sleeve_candidate_width import PANEL, raw_cap
from sleeve_surface_distance import (
    distance,
    registered_patch,
    station_edges,
    station_on_edge,
)
from test_released_sleeve_area import mesh_from
from test_transverse_sleeve_tape import panel_registration, release_surface, resolution


def trace(folder, src, rows, tmp):
    actual = load_garmentcode(read(src))
    mesh = mesh_from(src, tmp / "mesh", folder.name, resolution(folder.parent))
    surface = release_surface(folder, folder.name)
    faces, hits, _, vertices, archive = panel_registration(mesh, surface)
    patch, reason = registered_patch(faces, hits, vertices, archive)
    if patch is None:
        raise ValueError(reason)
    panel = mesh.panels[PANEL]
    edges = station_edges(panel, raw_cap(actual))
    flat = np.asarray(panel.panel_vertices) * 10
    for label, f in (("quarter", 0.25), ("half", 0.5)):
        F = distance(flat, faces, edges, f)[0]
        M = distance(patch, faces, edges, f, station_coords=flat)[0]
        S = distance(patch, faces, edges, f)[0]
        if (
            None in (F, M, S)
            or max(
                abs(v - float(rows[src][label + "_mm"]))
                for v, src in ((F, "geo_flat"), (S, "geo_surface"))
            )
            > 1e-5
        ):
            raise ValueError("Single-station controls did not reproduce")
        travel = []
        for edge in edges:
            a, b, t = station_on_edge(flat, edge, f)
            i = int(np.flatnonzero(edge == a).item())
            if edge[i + 1] != b:
                raise ValueError("Boundary address mismatch")
            lengths = np.linalg.norm(np.diff(patch[edge], axis=0), axis=1)
            travel.append(abs(lengths[:i].sum() + t * lengths[i] - f * lengths.sum()))
        if abs(S - M) > sum(travel) + 0.005:
            raise ValueError("Distance moved beyond the two boundary paths")
        yield dict(
            station=label,
            flat_mm=F,
            same_material_mm=M,
            draped_station_mm=S,
            material_change_mm=M - F,
            station_change_mm=S - M,
            boundary_travel_a_mm=travel[0],
            boundary_travel_b_mm=travel[1],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "results", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    pairs = {}
    for r in table(args.results):
        if r["step"] == "0" and r["stations"] == "both":
            pairs.setdefault((r["block"], int(r["rank"])), {})[r["source"]] = r
    if len(pairs) != 30 or any(
        set(p) != {"geo_flat", "geo_surface"} for p in pairs.values()
    ):
        raise ValueError("Incomplete reconstruction of thirty paired measurements")
    order = sorted(
        pairs,
        key=lambda k: (
            abs(
                float(pairs[k]["geo_flat"]["half_mm"])
                - float(pairs[k]["geo_surface"]["half_mm"])
            ),
            k,
        ),
    )
    rows = []
    for i in (14, 15, 26, 27, 28, 29):
        block, rank = order[i]
        cfg = read(args.root / (block + "_prior128") / "registration.json")
        gid = cfg["cases"][rank - 1]
        folder = args.dataset.joinpath(*gid.split("__"))
        src = folder / (folder.name + "_specification.json")
        if digest(src) != cfg["native"][gid]["spec_hash"]:
            raise ValueError("Released pattern changed")
        with TemporaryDirectory(dir=args.output.parent) as tmp:
            rows.extend(
                dict(block=block, rank=rank, absolute_half_error_rank=i + 1, **r)
                for r in trace(folder, src, pairs[block, rank], Path(tmp))
            )
    with args.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
