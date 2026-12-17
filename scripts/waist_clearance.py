"""Cross the two avatars with a vertical waist fixture on the trouser references."""

import argparse
import itertools
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from complete_leg_routing import replay
from diagnose_assembly_stages import intersections
from direct_gather_mode import finish
from predict_stitch_program import digest, read, record_json
from route_inseams import Route, hems, wind
from scipy.spatial import ConvexHull
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature

from sewable.pipeline.body import load_obj_body, procedural_body
from sewable.pipeline.xpbd import XPBDConfig, build_constraints
from sewable.pipeline.xpbd_warp import simulate_warp


def waist(mesh):
    sewn = {k for a, b, _ in mesh.stitch_refs for k in [a, b]}
    paths = [
        ids
        for k, ids in mesh.edge_vertices.items()
        if k not in sewn and mesh.x[ids, 1].mean() > 700
    ]
    ids = np.unique(np.concatenate(paths))
    if (
        not (960 <= mesh.x[ids, 1].min() and mesh.x[ids, 1].max() <= 1350)
        or np.ptp(mesh.x[ids, 1]) > 1e-5
    ):
        raise ValueError("Expected horizontal waist in torso band")
    segments = [
        tuple(sorted([i, j])) for path in paths for i, j in itertools.pairwise(path)
    ]
    bridges = {
        tuple(sorted([i, j])) for i, j in mesh.all_seam_pairs() if i in ids and j in ids
    }
    adj = {i: set() for i in ids}
    for i, j in segments + list(bridges):
        adj[i].add(j)
        adj[j].add(i)
    if any(len(n) != 2 for n in adj.values()) or len(segments) + len(bridges) != len(
        ids
    ):
        raise ValueError("Not a simple waist")
    visited = set()
    todo = [ids[0]]
    while todo:
        i = todo.pop()
        if i not in visited:
            visited.add(i)
            todo.extend(adj[i])
    if len(visited) != len(ids):
        raise ValueError("Disconnected waistband")
    a, b = np.asarray(segments).T
    rest = np.linalg.norm(mesh.rest_2d[a] - mesh.rest_2d[b], axis=1).sum()
    return ids, len(bridges), rest


def hull(vertices, faces, height):
    a = vertices[faces].reshape(-1, 3)
    b = vertices[np.roll(faces, 1, axis=1)].reshape(-1, 3)
    cut = (a[:, 1] > height) != (b[:, 1] > height)
    a, b = a[cut], b[cut]
    cross = a + (b - a) * ((height - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None]
    if np.any((np.abs(cross[:, 0]) > 220) & (np.abs(cross[:, 0]) < 280)):
        raise ValueError("Ambiguous arm separation")
    return ConvexHull(cross[abs(cross[:, 0]) < 250][:, [0, 2]]).area


class Fixture(Route):
    def __init__(self, mesh, ids):
        super().__init__(mesh)
        self.waist = ids
        self.level = mesh.x[ids, 1] * 0.001

    def accept(self, x):
        x = super().accept(x)
        x[self.waist, 1] = np.maximum(x[self.waist, 1], self.level)
        return x


def distance(body, x):
    if body.analytic is not None:
        return body.sdf(x)
    import igl

    return igl.signed_distance(
        np.ascontiguousarray(x, dtype=float), body.vertices, body.faces
    )[0]


def closed(v, split, sign):
    gap = max(np.linalg.norm(v[i] - v[i - 1]) for i in (0, split))
    u = v.astype(float, copy=True)
    u[:, 0] *= 100 / 115
    u[:, 2] += 30
    return bool(
        gap <= 3
        and u[:, 1].min() >= 90
        and u[:, 1].max() <= 900
        and wind(u, sign) == 1
        and wind(u, -sign) == 0
    )


def readout(x, body, m, cs, rings, ids, static):
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite frame")
    n = sum(closed(x[p], k, s) for s, (p, k) in rings.items())
    _, remote, _ = intersections(x, m, cs.node)
    sd = distance(body, x)
    if not np.isfinite(sd).all():
        raise ValueError("Nonfinite signed distance")
    inside = int((sd < 0).sum())
    gap = np.linalg.norm(x[cs.sew_idx[:, 0]] - x[cs.sew_idx[:, 1]], axis=1).max()
    a, b = m.edges().T
    strain = np.abs(
        np.linalg.norm(x[a] - x[b], axis=1)
        / np.linalg.norm(m.rest_2d[a] - m.rest_2d[b], axis=1)
        - 1
    )
    return {
        "closed": n,
        "remote": remote,
        "inside": inside,
        "gap_um": round(gap * 1000),
        "min_y_mm": round(x[ids, 1].min()),
        "max_y_mm": round(x[ids, 1].max()),
        "strain95_ppm": round(np.percentile(strain, 95) * 1e6),
        "static": int(static),
        "clean": int(static and n == 2 and not remote and not inside and gap <= 3),
    }


def simulate(path, m, body, cfg, guide):
    record = path.with_suffix(".json")
    if not record.exists():
        if path.exists():
            raise ValueError("Unsealed simulation")
        result = simulate_warp(m.copy(), body, cfg, step_filter=guide)
        if guide.steps != 2400 or result.meta["stopped_by"] != "frame_cap":
            raise ValueError("Incomplete trial")
        np.savez_compressed(
            path,
            history=np.array(result.positions),
            frames=np.array(result.frames),
            final=result.final,
        )
        record_json(
            record, {"sha256": digest(path), "converged": bool(result.converged)}
        )
    if digest(path) != read(record)["sha256"]:
        raise ValueError("Changed trajectory")
    return read(record)["converged"]


def run(paired, refs, vec, assembly, controls, route, avatar, out, first):
    meta, _ = inputs(assembly, "all", "trace_gain_assembly")
    prev, rf = inputs(controls, "all", "check_gain_assembly")
    pm, pf = inputs(route, "all", "route_inseams")
    cfg = XPBDConfig.from_dict(meta["cfg"])
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or prev["assembly"] != digest(assembly / "all/done.json")
        or pm["assembly"] != prev["assembly"]
        or pm["controls"] != digest(controls / "all/done.json")
        or pm["generated"]
        or prev["refs"] != digest(refs)
        or meta["indices"] != [9, 99, 107]
        or read(vec / "protocol.json")["paired"] != digest(paired / "paired.json")
        or meta["inputs"][0] != digest(vec / "all/done.json")
        or any(
            digest(Path("sewable") / (k + ".py")) != v
            for k, v in meta["modules"].items()
        )
    ):
        raise ValueError("Source mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "route": digest(route / "all/done.json"),
            "avatar": digest(avatar),
            "helpers": signature(
                (
                    "route_inseams",
                    "complete_leg_routing",
                    "diagnose_assembly_stages",
                    "direct_gather_mode",
                    "score_coupled_images",
                    "score_stitch_program",
                )
            ),
        },
    )
    bodies = {"capsule": procedural_body(), "mean": load_obj_body(avatar, units="auto")}
    probe = np.array(
        [[s * 115, y, -30] for s in (-1, 1) for y in range(90, 901)], float
    )
    for b in bodies.values():
        if not np.all(distance(b, probe) < -1):
            raise ValueError("Probe outside leg")
    val = cohort(paired, refs)
    rows = []
    bounds = []
    files = {}
    for idx, i in enumerate(meta["indices"][: 1 if first else 2], 1):
        label = f"layout_{idx}"
        p, _ = reference(val[i - 1])
        mesh, _, _ = replay(p, controls, label, rf)
        cs = build_constraints(mesh, cfg)
        rings = hems(mesh)
        ids, count, length = waist(mesh)
        y = float(mesh.x[ids, 1].mean())
        cap = 250 * np.pi + 240
        mean = hull(bodies["mean"].vertices, bodies["mean"].faces, y)
        bounds.append(
            {
                "subset": label,
                "height_mm": round(y),
                "bridges": count,
                "rest_um": round(length * 1000),
                "capsule_um": round(cap * 1000),
                "mean_um": round(mean * 1000),
                "extension_lower_ppm": int(
                    np.floor(((cap - 3 * count) / length - 1) * 1e6)
                ),
            }
        )
        print(bounds[-1], flush=True)
        for key, body in bodies.items():
            for support in (0, 1):
                if key == "capsule" and not support:
                    for name in ("guide.npz", "guide.json"):
                        if digest(route / label / name) != pf[label + "/" + name]:
                            raise ValueError("Changed original")
                    path = route / label / "guide.npz"
                    static = read(route / label / "guide.json")["converged"]
                else:
                    path = out / f"{label}_{key}_{support}.npz"
                    print(path.stem, flush=True)
                    static = simulate(
                        path,
                        mesh,
                        body,
                        cfg,
                        Fixture(mesh, ids) if support else Route(mesh),
                    )
                    for file in [path, path.with_suffix(".json")]:
                        files[file.name] = digest(file)
                with np.load(path, allow_pickle=False) as h:
                    hist = h["history"]
                    frames = list(h["frames"])
                    np.testing.assert_array_equal(
                        h["final"].astype(hist.dtype), hist[frames.index(239)]
                    )
                    for f in (40, 60, 239):
                        x = (
                            h["final"]
                            if f == 239
                            else hist[frames.index(f)].astype(float)
                        )
                        rows.append(
                            {
                                "subset": label,
                                "body": key,
                                "fixture": support,
                                "frame": f,
                                **readout(
                                    x, body, mesh, cs, rings, ids, static and f == 239
                                ),
                            }
                        )
                print(rows[-1], flush=True)
    finish(
        out,
        "first" if first else "all",
        files,
        {"waist_bounds.csv": bounds, "waist_support.csv": rows},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "paired",
        "refs",
        "vec",
        "assembly",
        "controls",
        "route",
        "avatar",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
