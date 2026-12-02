"""Follow a transverse material mark from a released sleeve pattern through draping and editing."""

import argparse
import csv
import json
import shutil
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
import yaml
from assemble_routed_seam_memory import BoxMesh
from bound_pattern_contour_distance import contour_bounds
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from restore_marked_sleeve_curves import cap_refs
from scipy.spatial import cKDTree
from sleeve_surface_distance import distance, registered_patch, station_edges
from test_draped_underarm_tape import infer
from test_material_conditioned_sleeve_tape import releases
from test_three_sleeve_actions import measure

from sewable.core.pattern import load_garmentcode

PANEL = "right_sleeve_f"


def stations(xy, ends, cap, fraction):
    marks = []
    for i in ((cap - 1) % len(ends), (cap + 1) % len(ends)):
        pair = list(ends[i])
        if pair[1] in ends[cap]:
            pair.reverse()
        if pair[0] not in ends[cap] or pair[1] in ends[cap]:
            raise ValueError("Ambiguous cap corner")
        x, y = xy[pair]
        marks.append(x + fraction * (y - x))
    return np.array(marks)


def flat_line(pat, fraction):
    panel = pat.panels[PANEL]
    cap = cap_refs(pat)[PANEL][1]
    if any(
        panel.edges[j % len(panel.edges)].kind != "line" for j in (cap - 1, cap + 1)
    ):
        raise ValueError("Expected two straight edges adjacent to the cap")
    return stations(np.asarray(panel.vertices), panel.endpoints, cap, fraction)


def norm(line):
    return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


def crossed_faces(xy, faces, mark):
    """Clip a planar segment to material triangles and cover it once, in order."""
    tri = xy[faces]
    mat = np.stack((tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=-1)
    live = np.flatnonzero(abs(np.linalg.det(mat)) > 1e-10)

    def weights(x):
        uv = np.linalg.solve(mat[live], (x - tri[live, 0])[..., None])[..., 0]
        return np.column_stack((1 - uv.sum(axis=1), uv))

    w = weights(mark[0])
    delta = weights(mark[1]) - w
    lo = np.zeros(len(w))
    hi = np.ones(len(w))
    for col, rate in zip(w.T, delta.T, strict=True):
        up = rate > 1e-11
        down = rate < -1e-11
        lo[up] = np.maximum(lo[up], -col[up] / rate[up])
        hi[down] = np.minimum(hi[down], -col[down] / rate[down])
        hi[~(up | down) & (col < -1e-8)] = -1
    active = np.flatnonzero(hi - lo > 1e-9)
    pos = 0.0
    spans = []
    for j in sorted(active, key=lambda i: (lo[i], -hi[i])):
        if hi[j] <= pos + 1e-9:
            continue
        if lo[j] > pos + 1e-7:
            return []
        spans.append((faces[live[j]], w[j] + pos * delta[j], w[j] + hi[j] * delta[j]))
        pos = hi[j]
    return spans if pos >= 1 - 1e-7 else []


def release_surface(folder, sid):
    box, final = [
        trimesh.load(folder / (sid + "_" + k + ".ply"), process=False, force="mesh")
        for k in ("boxmesh", "sim")
    ]
    if (
        len(box.vertices) != len(final.vertices)
        or not np.array_equal(box.faces, final.faces)
        or box.visual.kind != "texture"
        or not np.array_equal(box.visual.uv, final.visual.uv)
    ):
        raise ValueError("Released material topology changed")
    return (
        cKDTree(np.asarray(box.vertices) * 10),
        np.asarray(final.vertices) * 10,
        {tuple(sorted(f)) for f in box.faces},
    )


@lru_cache(None)
def resolution(body_folder):
    return yaml.safe_load(
        (body_folder / "dataset_properties_default_body.yaml").read_text()
    )["sim"]["config"]["resolution_scale"]


def observed_lines(tmp, folder, sid, actual, fractions, segmented):
    path = tmp / (sid + "_specification.json")
    shutil.copyfile(folder / path.name, path)
    mesh = BoxMesh(str(path), resolution(folder.parent))
    mesh.load()
    return marks_on_mesh(
        mesh, actual, release_surface(folder, sid), fractions, segmented
    )


def raw_cap(actual):
    n = cap_refs(actual)[PANEL][1]
    return (
        len(actual.panels[PANEL].edges) - 1 - n
        if actual.panels[PANEL].meta.get("reversed")
        else n
    )


def panel_registration(mesh, surface):
    panel = mesh.panels[PANEL]
    ids = [
        mesh.verts_loc_glob[PANEL, i]
        if i < panel.n_stitches
        else panel.glob_offset + i - panel.n_stitches
        for i in range(len(panel.panel_vertices))
    ]
    box = np.asarray(mesh.vertices)[ids] * 10
    tree, final, arch_faces = surface
    hits = tree.query_ball_point(box, 0.001)
    faces = np.asarray(panel.panel_faces)
    return faces, hits, box, final, arch_faces


def marks_on_mesh(mesh, actual, surface, fractions, segmented=False):
    panel = mesh.panels[PANEL]
    xy = np.asarray(panel.panel_vertices) * 10
    ends = [[e.vertex_range[0], e.vertex_range[-1]] for e in panel.edges]
    rawcap = raw_cap(actual)
    faces, hits, box, final, arch_faces = panel_registration(mesh, surface)
    if segmented:
        patch, reason = registered_patch(faces, hits, final, arch_faces)
        edges = station_edges(panel, rawcap)
    result = {}
    for fraction in fractions:
        mark = stations(xy, ends, rawcap, fraction)
        flat = norm(mark)
        if abs(flat - norm(flat_line(actual, fraction))) > 0.01:
            raise ValueError("Native panel and parser disagree on transverse stations")
        spans = crossed_faces(xy, np.asarray(panel.panel_faces), mark)
        row = {
            "flat": flat,
            "box": None,
            "surface": None,
            "chord": None,
            "triangles": 0,
            "missing": "outside_panel",
        }
        tracks = [[], [], []]
        for face, start, end in spans:
            # Each native face must be present in the released material mesh.
            candidates = [
                p
                for p in product(*(hits[i] for i in face))
                if tuple(sorted(p)) in arch_faces
            ]
            if not candidates:
                row["missing"] = "unregistered_triangle"
                break
            target = final[list(candidates[0])]
            if any(
                np.linalg.norm(final[list(p)] - target, axis=1).max() > 0.001
                for p in candidates[1:]
            ):
                row["missing"] = "ambiguous_uv_copy"
                break
            for track, tri in zip(tracks, (xy[face], box[face], target), strict=True):
                a, b = start @ tri, end @ tri
                if track and np.linalg.norm(a - track[-1]) > 0.002:
                    raise ValueError("Discontinuous material path")
                if not track:
                    track.append(a)
                track.append(b)
        else:
            if spans:
                f, b, d = map(np.array, tracks)
                if abs(norm(f) - flat) > 0.002:
                    raise ValueError("Incomplete flat material length")
                row.update(
                    box=norm(b),
                    surface=norm(d),
                    chord=norm(d[[0, -1]]),
                    triangles=len(spans),
                    missing="",
                )
        if segmented:
            row.update(
                geo_missing=reason,
                geo_flat=distance(xy, faces, edges, fraction)[0],
                geo_material=None,
                geo_surface=None,
                geo_chord=None,
            )
            if patch is not None:
                row["geo_material"] = distance(patch, faces, edges, fraction, xy)[0]
                row["geo_surface"], row["geo_chord"] = distance(
                    patch, faces, edges, fraction
                )
                if (
                    row["surface"] is not None
                    and row["geo_material"] is not None
                    and row["geo_material"] > row["surface"] + 0.005
                ):
                    raise ValueError("Shortest tape exceeds registered material path")
        result[fraction] = row
    return result


def candidate_geodesics(src, tmp, sid, res, fractions):
    tmp.mkdir()
    dest = tmp / (sid + "_specification.json")
    shutil.copyfile(src, dest)
    pat = load_garmentcode(read(src))
    mesh = BoxMesh(str(dest), res)
    mesh.load()
    panel = mesh.panels[PANEL]
    edges = station_edges(panel, raw_cap(pat))
    return {
        f: distance(
            np.asarray(panel.panel_vertices) * 10,
            np.asarray(panel.panel_faces),
            edges,
            f,
        )[0]
        for f in fractions
    }


def released_task(gid, folder, truth, tmp):
    sid = folder.name
    actual = load_garmentcode(read(folder / (sid + "_specification.json")))
    goal = load_garmentcode(native_spec(gid, folder, 1.1 * truth))
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    receipt = tmp / "input.json"
    receipt.write_text(json.dumps(native_spec(gid, folder, 1.2)))

    @lru_cache(None)
    def repair(val):
        if val == 1.2:
            return receipt
        f = tmp / ("repair_" + float(val).hex() + ".json")
        edit_file(receipt, f, arm, val, absolute=True)
        return f

    @lru_cache(None)
    def grade(val):
        if val is None:
            return 0, 0
        cut = repair(val)
        edit = tmp / ("edit_" + float(val).hex() + ".json")
        edit_file(cut, edit, arm, 1.1)
        passing = []
        for pat, target in ((read(cut), actual), (read(edit), goal)):
            passing.append(
                bool(
                    measure(pat, target, 1)["cap_and_joins"]
                    and contour_bounds(load_garmentcode(pat), target)["within"]
                )
            )
        return tuple(map(int, passing))

    return actual, repair, grade


def case(gid, folder, rank, truth, tmp, segmented=False, calibration=None):
    sid = folder.name
    actual, repair, grade = released_task(gid, folder, truth, tmp)
    fractions = (0.25,) if calibration is not None else (0.25, 0.5)
    obs = observed_lines(tmp, folder, sid, actual, fractions, segmented)
    if segmented:
        refs = [
            candidate_geodesics(
                repair(r), tmp / str(r), sid, resolution(folder.parent), fractions
            )
            for r in (1.0, 1.2)
        ]
    for frac in fractions:
        o = obs[frac]
        low, high = [
            norm(flat_line(load_garmentcode(read(repair(r))), frac)) for r in (1.0, 1.2)
        ]
        sources = (
            ("geo_flat", "geo_material", "geo_surface", "geo_chord")
            if segmented
            else ("flat", "surface", "chord")
        )
        if segmented:
            low, high = [ref[frac] for ref in refs]
        for source in sources:
            for rounding in (5, 0):
                length = o[source]
                value = (
                    length
                    if not rounding or length is None
                    else rounding * int(np.floor(length / rounding + 0.5))
                )
                choice = infer(value, low, high)
                first, second = grade(choice)
                row = {
                    "rank": rank,
                    "ratio": truth,
                    "fraction": frac,
                    "source": source,
                    "ruler_mm": rounding,
                    **o,
                    "low_mm": low,
                    "high_mm": high,
                    "reading_mm": value,
                    "choice": choice,
                    "repair": first,
                    "edit": second,
                    "joint": first * second,
                    "keep_joint": int(all(grade(1.2))),
                    "supplied_joint": int(all(grade(truth))),
                }
                if calibration is not None and source == "geo_surface":
                    estimate = infer(
                        value,
                        low + calibration if low is not None else None,
                        high + calibration if high is not None else None,
                    )
                    c, d = grade(estimate)
                    row.update(
                        offset_mm=calibration,
                        calibrated_choice=estimate,
                        calibrated_repair=c,
                        calibrated_edit=d,
                        calibrated_joint=c * d,
                    )
                    yield row
                elif calibration is None:
                    yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("registry", "dataset", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--segmented-surface", action="store_true")
    p.add_argument("--calibrate-five", type=Path)
    p.add_argument("--donor-registry", type=Path)
    a = p.parse_args()
    rows = []
    registry = read(a.registry)
    correction = None
    if a.calibrate_five:
        old = read(a.donor_registry)
        if (
            not a.segmented_surface
            or old["rank_range"] != [1025, 1152]
            or registry["rank_range"] != [513, 640]
            or set(old["cases"]) & set(registry["cases"])
        ):
            raise ValueError("Unexpected transferring cohorts")
        with a.calibrate_five.open() as f:
            donors = [
                r
                for r in csv.DictReader(f)
                if r["source"] == "geo_surface"
                and float(r["fraction"]) == 0.25
                and r["ruler_mm"] == "0"
            ]
        expected = {
            i: old["native"][gid]["declared_left_right"][1]
            for i, gid in enumerate(old["cases"], 1)
            if 1 <= old["native"][gid]["declared_left_right"][1] <= 1.2
        }
        if (
            len(donors) != 5
            or {int(r["rank"]): float(r["ratio"]) for r in donors} != expected
        ):
            raise ValueError("Calibrating observations changed")
        correction = median(
            float(r["geo_surface"])
            - float(r["low_mm"])
            - (float(r["ratio"]) - 1) / 0.2 * (float(r["high_mm"]) - float(r["low_mm"]))
            for r in donors
        )
    for rank, gid, folder, truth, _ in releases(registry, a.dataset):
        with TemporaryDirectory(dir=a.out.parent) as tmp:
            rows.extend(
                case(
                    gid, folder, rank, truth, Path(tmp), a.segmented_surface, correction
                )
            )
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
