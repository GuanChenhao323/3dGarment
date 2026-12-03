"""Test one simulated 50-mm material gauge on the observed sleeve surface."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from assemble_routed_seam_memory import BoxMesh
from compare_sleeve_width_profiles import SITES
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from resolve_plain_sleeve_reach import table
from sleeve_candidate_width import PANEL, raw_cap
from sleeve_query_geometry import rounded
from sleeve_surface_distance import registered_patch
from test_open_sleeve_intents import BLOCKS, observation_candidates
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import (
    crossed_faces,
    marks_on_mesh,
    panel_registration,
    release_surface,
    released_task,
    resolution,
    stations,
)
from transfer_sleeve_width_covariance import fit, infer, records


def gauge(mesh, pat, surface):
    panel = mesh.panels[PANEL]
    faces, hits, _, final, arch_faces = panel_registration(mesh, surface)
    xyz, reason = registered_patch(faces, hits, final, arch_faces)
    if xyz is None:
        return None, reason
    xy = np.asarray(panel.panel_vertices) * 10
    ends = [[e.vertex_range[0], e.vertex_range[-1]] for e in panel.edges]
    tips = stations(xy, ends, raw_cap(pat), 0.5)
    direction = tips[1] - tips[0]
    span = np.linalg.norm(direction)
    if span < 50:
        return None, "panel_narrower_than_mark"
    center = tips.mean(axis=0)
    arm = 25 * direction / span
    pieces = crossed_faces(xy, faces, np.array([center - arm, center + arm]))
    if not pieces:
        return None, "mark_outside_panel"
    lengths = []
    for points in (xy, xyz):
        length = 0.0
        prev = None
        for face, a, b in pieces:
            start, end = a @ points[face], b @ points[face]
            if prev is not None and np.linalg.norm(start - prev) > 0.002:
                raise ValueError("Broken gauge registration")
            length += np.linalg.norm(end - start)
            prev = end
        lengths.append(float(length))
    if abs(lengths[0] - 50) > 0.002 or lengths[1] <= 0:
        raise ValueError("Incorrect reference gauge length")
    return lengths[1], "measured"


def trial(c, folder, cal, ref, w):
    sid = folder.name
    for suffix, key in (
        ("_specification.json", "spec"),
        ("_design_params.yaml", "design"),
    ):
        if digest(folder / (sid + suffix)) != c[key]:
            raise ValueError("Changed source")
    pat, repair, grade = released_task(
        c["gid"], folder, c["truth"], w, program_bounds=True
    )
    path = w / (sid + "_specification.json")
    shutil.copyfile(folder / path.name, path)
    mesh = BoxMesh(str(path), resolution(folder.parent))
    mesh.load()
    surface = release_surface(folder, sid)
    mark, status = gauge(mesh, pat, surface)
    width = marks_on_mesh(mesh, pat, surface, SITES, True)
    y = np.array(
        [
            rounded(width[s]["geo_surface"], 5)
            if width[s]["geo_surface"] is not None
            else np.nan
            for s in SITES
        ]
    )
    lo, hi = (
        np.array([d[s] for s in SITES], dtype=float)
        for d in observation_candidates(folder, repair(1.2), w, SITES)
    )
    rows = []
    for mode in ("diagonal", "sham_50", "gauge_5mm", "gauge_1mm", "gauge_exact"):
        size = 50.0
        mean = cal[0]
        if mode != "diagonal" and mark is not None:
            mean = np.zeros_like(mean)
            if mode == "gauge_exact":
                size = mark
            elif mode in ("gauge_5mm", "gauge_1mm"):
                size = rounded(mark, 5 if mode == "gauge_5mm" else 1)
        if size <= 0:
            raise ValueError("Invalid gauge measurement")
        q = infer(lo, hi, y * 50 / size, (mean, *cal[1:]), "diagonal")
        rep, ed = grade(q)
        if mode == "diagonal":
            match = (q is None and not ref["choice"]) or (
                q is not None and ref["choice"] and abs(q - float(ref["choice"])) < 1e-8
            )
            if not match or (rep, ed) != (int(ref["repair"]), int(ref["edit"])):
                raise ValueError("Original receiver grades changed")
        rows.append(
            {
                "mode": mode,
                "status": status,
                "mark_mm": mark,
                "ratio": c["truth"],
                "choice": q,
                "repair": rep,
                "edit": ed,
                "joint": rep * ed,
            }
        )
    return rows


def run(a):
    data = [d for (b, _), d in records(a.reports).items() if b in BLOCKS]
    cal = fit(data)
    if cal[2] != 30:
        raise ValueError("Different donors")
    a.out.mkdir(parents=True, exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "studies": [digest(p / "registration.json") for p in a.studies],
        "baseline": [digest(p / "test_scores.csv") for p in a.studies],
        "donors": [
            digest(a.reports / f"cap_profile_release_{b}.csv") for b in sorted(BLOCKS)
        ],
        "length_mm": 50,
        "station": 0.5,
    }
    record_json(a.out / "protocol.json", stamp)
    for idx, p in enumerate(a.studies):
        ref = {
            int(r["rank"]): r
            for r in table(p / "test_scores.csv")
            if r["rule"] == "diagonal"
        }
        cases = read(p / "registration.json")["cases"]
        if set(ref) != set(range(1, len(cases) + 1)):
            raise ValueError("Different registered roster")
        rows = []
        for rank, c in enumerate(cases, 1):
            path = a.out / f"case_{idx}_{rank}.json"
            if not path.exists():
                with TemporaryDirectory(dir=a.out) as td:
                    result = trial(
                        c,
                        a.dataset.joinpath(*c["gid"].split("__")),
                        cal,
                        ref[rank],
                        Path(td),
                    )
                record_json(path, {"code": stamp["code"], "rows": result})
            case = read(path)
            if case["code"] != stamp["code"]:
                raise ValueError("Changed gauge protocol")
            rows.extend(dict(rank=rank, **r) for r in case["rows"])
        save(a.out / f"scores_{idx}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "reports", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("studies", nargs="+", type=Path)
    run(p.parse_args())
