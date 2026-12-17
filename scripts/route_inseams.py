"""Replay gain cases with a lateral inseam guide removed before gravity."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from diagnose_assembly_stages import intersections
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from trace_gain_assembly import ARMS, prepare

from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import XPBDConfig, build_constraints
from sewable.pipeline.xpbd_warp import simulate_warp


def guides(mesh):
    sides = {}
    for pair in mesh.seam_pairs:
        x = mesh.x[pair]
        if (
            x[:, :, 1].max() >= 800
            or abs(x[:, :, 0]).max() >= 100
            or not np.all(x[:, 0, 2] * x[:, 1, 2] < 0)
        ):
            continue
        sign = int(np.sign(x[:, :, 0].mean()))
        if sign in sides or not sign:
            raise ValueError("Ambiguous guide")
        sides[sign] = np.unique(pair)
    if set(sides) != {-1, 1}:
        raise ValueError("Expected two inseams")
    ids = np.union1d(*sides.values())
    return ids, 0.008 * (np.isin(ids, sides[1]).astype(int) - np.isin(ids, sides[-1]))


class Route:
    def __init__(self, mesh):
        self.ids, self.target = guides(mesh)

    def initialize(self, cs, x):
        self.steps = 0
        self.start = x[self.ids, 0].copy()
        return x

    def accept(self, x):
        self.steps += 1
        if self.steps <= 400:
            t = min(1.0, self.steps / 200)
            x[self.ids, 0] = (1 - t) * self.start + t * self.target
        return x


def hems(mesh):
    sewn = {key for a, b, _ in mesh.stitch_refs for key in (a, b)}
    pairs = {tuple(sorted(u)) for part in mesh.seam_pairs for u in part}
    paths = [
        p
        for k, p in mesh.edge_vertices.items()
        if k not in sewn and mesh.x[p, 1].mean() < 700
    ]
    rings = {}
    if len(paths) != 4:
        raise ValueError("Expected four hem edges")
    while paths:
        p = paths.pop()
        options = [
            (j, q)
            for j, path in enumerate(paths)
            for q in (path, path[::-1])
            if tuple(sorted((p[-1], q[0]))) in pairs
            and tuple(sorted((q[-1], p[0]))) in pairs
        ]
        if len(options) != 1:
            raise ValueError("Ambiguous bridge")
        j, q = options[0]
        paths.pop(j)
        ids = np.r_[p, q]
        side = int(np.sign(mesh.x[ids, 0].mean()))
        rings[side] = (ids, len(p))
    if set(rings) != {-1, 1}:
        raise ValueError("Invalid hem sides")
    return rings


def wind(v, side):
    p = v[:, [0, 2]] - [100 * side, 0]
    q = np.roll(p, -1, axis=0)
    d = q - p
    t = np.clip(-(p * d).sum(1) / np.maximum((d * d).sum(1), 1e-18), 0, 1)
    if np.min(np.linalg.norm(p + t[:, None] * d, axis=1)) < 1e-6:
        return None
    a = np.arctan2(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0], (p * q).sum(1))
    return abs(round(a.sum() / (2 * np.pi)))


def threaded(v, split, side):
    gap = max(np.linalg.norm(v[i] - v[i - 1]) for i in [0, split])
    valid = (
        v[:, 1].min() >= 90
        and v[:, 1].max() <= 900
        and wind(v, side) == 1
        and wind(v, -side) == 0
    )
    return bool(valid), float(gap)


def measure(x, body, m, cs, rings, static, last):
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite frame")
    checks = [threaded(x[ids], split, side) for side, (ids, split) in rings.items()]
    _, remote, _ = intersections(x, m, cs.node)
    inside = int((body.sdf(x) < 0).sum())
    gap = np.linalg.norm(x[cs.sew_idx[:, 0]] - x[cs.sew_idx[:, 1]], axis=1).max()
    closed = sum(ok and g <= 3 for ok, g in checks)
    return {
        "wrapped": sum(ok for ok, g in checks),
        "closed": closed,
        "bridge_um": round(1000 * max(g for ok, g in checks)),
        "gap_um": round(1000 * gap),
        "inside": inside,
        "remote": remote,
        "top_mm": round(x[:, 1].max()),
        "static": int(last and static),
        "clean": int(
            last and static and closed == 2 and not inside and not remote and gap <= 3
        ),
    }


def simulate_to(folder, m, body, cfg):
    folder.mkdir(exist_ok=True)
    path = folder / "guide.npz"
    receipt = folder / "guide.json"
    if not receipt.exists():
        if path.exists():
            raise ValueError("Unsealed trajectory")
        guide = Route(m)
        result = simulate_warp(m.copy(), body, cfg, step_filter=guide)
        if guide.steps != 2400 or result.meta["stopped_by"] != "frame_cap":
            raise ValueError("Incomplete run")
        np.savez_compressed(
            path,
            history=np.array(result.positions),
            frames=np.array(result.frames),
            final=result.final,
        )
        record_json(
            receipt,
            {
                "sha256": digest(path),
                "converged": bool(result.converged),
                "guided": len(guide.ids),
            },
        )
    z = read(receipt)
    if digest(path) != z["sha256"]:
        raise ValueError("Changed trajectory")
    return z


def run(
    paired, refs, vec, common, base, grade, assembly, controls, out, first, generated
):
    meta, af = inputs(assembly, "all", "trace_gain_assembly")
    prev, rf = inputs(controls, "all", "check_gain_assembly")
    roots = (vec, common, base, grade)
    cfg = XPBDConfig.from_dict(meta["cfg"])
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or prev["assembly"] != digest(assembly / "all/done.json")
        or prev["refs"] != digest(refs)
        or read(vec / "protocol.json")["paired"] != digest(paired / "paired.json")
        or meta["inputs"] != [digest(p / "all/done.json") for p in roots]
        or any(
            digest(Path("sewable") / (k + ".py")) != v
            for k, v in meta["modules"].items()
        )
        or meta["indices"] != [9, 99, 107]
        or (cfg.device, cfg.frame_cap, cfg.substeps, cfg.zero_gravity_frames)
        != ("cpu", 240, 10, 40)
    ):
        raise ValueError("Source mismatch")
    locks = [
        inputs(p, "all", n)[1]
        for p, n in zip(
            roots,
            (
                "draw_panel_vectors",
                "project_common_start",
                "grade_panel_vectors",
                "grade_action_lookup",
            ),
            strict=True,
        )
    ]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "controls": digest(controls / "all/done.json"),
            "assembly": prev["assembly"],
            "generated": generated,
            "helpers": signature(
                (
                    "trace_gain_assembly",
                    "check_gain_assembly",
                    "diagnose_assembly_stages",
                    "direct_gather_mode",
                )
            ),
        },
    )
    val = cohort(paired, refs) if not generated else None
    body = procedural_body()
    rows = []
    files = {}
    for idx, i in enumerate(meta["indices"], 1):
        if first and idx > 1:
            break
        label = f"layout_{idx}"
        if generated:
            prepared, _ = prepare(
                *(checked(p, h, i) for p, h in zip(roots, locks, strict=True))
            )
            patterns = {k: prepared[k][0] for k in ARMS}
        else:
            patterns = {"reference": reference(val[i - 1])[0]}
        for method, p in patterns.items():
            parent, hashes, rel = (
                (assembly, af, label + "/" + method)
                if generated
                else (controls, rf, label)
            )
            audit = parent / rel / "audit.json"
            original = parent / rel / "pattern.npz"
            z = read(audit)["xpbd"]
            if (
                digest(audit) != hashes[rel + "/audit.json"]
                or digest(original) != z["sha256"]
                or z["frames_simulated"] != 240
            ):
                raise ValueError("Changed control")
            mesh = mesh_pattern(p, 25, use_triangle=True)
            mesh.x = place_metadata(mesh, p)
            cs = build_constraints(mesh, cfg)
            rings = hems(mesh)
            with np.load(original, allow_pickle=False) as h:
                for k, a in (
                    ("rest", mesh.rest_2d),
                    ("faces", mesh.faces),
                    ("vertex_panel", mesh.vertex_panel),
                    ("start", mesh.x),
                ):
                    np.testing.assert_array_equal(a, h[k])
            folder = out / rel
            folder.parent.mkdir(exist_ok=True)
            print(label, method, "guide", flush=True)
            guided = simulate_to(folder, mesh, body, cfg)
            for name in ("guide.npz", "guide.json"):
                files[rel + "/" + name] = digest(folder / name)
            for arm, path, record in (
                ("control", original, z),
                ("guide", folder / "guide.npz", guided),
            ):
                with np.load(path, allow_pickle=False) as h:
                    hist = h["history"]
                    frames = list(h["frames"])
                    np.testing.assert_array_equal(
                        h["final"].astype(hist.dtype), hist[frames.index(239)]
                    )
                    for f in [-1, 0, 10, 40, 60, 239]:
                        x = (
                            mesh.x
                            if f == -1
                            else h["final"]
                            if f == 239
                            else hist[frames.index(f)].astype(float)
                        )
                        counts = measure(
                            x, body, mesh, cs, rings, record["converged"], f == 239
                        )
                        rows.append(
                            dict(
                                subset=label, method=method, arm=arm, frame=f, **counts
                            )
                        )
                        if f in [60, 239]:
                            print(arm, f, counts, flush=True)
    stem = "leg_generated" if generated else "leg_reference"
    finish(out, "first" if first else "all", files, {stem + ".csv": rows})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "vec",
        "common",
        "base",
        "grade",
        "assembly",
        "controls",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--generated", action="store_true")
    run(**vars(ap.parse_args()))
