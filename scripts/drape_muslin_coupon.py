"""Drape paired digital muslin-dimension strips on a plane and sample the published scan offsets."""

import argparse
import json
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq, minimize_scalar

from sewable.pipeline.body import SDFGrid
from sewable.pipeline.mesh import GarmentMesh
from sewable.pipeline.xpbd import XPBDConfig, simulate


class Table:
    def sdf(self, x):
        return x[:, 1]

    def sdf_and_grad(self, x):
        return self.sdf(x), np.broadcast_to([0.0, 1.0, 0.0], x.shape)

    def ensure_grid(self):
        # Warp samples a grid in millimetres. A linear SDF interpolates exactly throughout it.
        h = 20.0
        y = np.arange(-100.0, 321.0, h)
        return SDFGrid(
            np.array([-400.0, -100.0, -300.0]),
            h,
            np.broadcast_to(y[None, :, None], (41, len(y), 31)).copy(),
        )


def strip_mesh(
    short,
    excess,
    mode,
    spacing,
    seed,
    band=None,
    *,
    allowance=0.0,
    layer_gap=0.0,
    upper="short",
    stitch_pitch=None,
    stitch_stride=1,
):
    long = short + excess
    knots = np.array([0.0, 30.0, short - 30.0, short])
    middle = np.array([0.0, 30.0, long - 30.0, long])
    proportional = knots * long / short
    # Identical triangle indices and segment counts under both registration choices.
    counts = np.ceil(
        np.maximum(np.diff(middle), np.diff(proportional)) / spacing
    ).astype(int)
    if stitch_pitch is not None:
        counts = np.maximum(1, np.rint(np.diff(knots) / stitch_pitch).astype(int))

    def grid(points):
        return np.r_[
            np.concatenate(
                [
                    np.linspace(a, b, n, endpoint=False)
                    for a, b, n in zip(points[:-1], points[1:], counts, strict=True)
                ]
            ),
            points[-1],
        ]

    xs = grid(knots) - short / 2
    xl = grid(middle if mode == "marked" else proportional) - long / 2
    if band is None:
        width = np.linspace(0, 100, int(np.ceil(100 / spacing)) + 1)
    else:
        width = np.r_[
            np.linspace(0, band, int(np.ceil(band / spacing)) + 1),
            np.linspace(band, 100, int(np.ceil((100 - band) / spacing)) + 1)[1:],
        ]
    # Both panels keep the same 100 mm of material on the measured side of the seam.
    extra_rows = int(np.ceil(allowance / spacing))
    if extra_rows:
        width = np.r_[np.linspace(-allowance, 0, extra_rows + 1)[:-1], width]
    ny = len(width) - 1
    nx = len(xs)
    blocks = []
    face_sets = []
    index = np.arange((ny + 1) * nx).reshape(ny + 1, nx)
    for k, (x, y) in enumerate(((xs, -width[::-1]), (xl, width))):
        blocks.append(np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2))
        a, b = index[:-1, :-1].ravel(), index[:-1, 1:].ravel()
        c, d = index[1:, :-1].ravel(), index[1:, 1:].ravel()
        alternate = (np.indices((ny, nx - 1)).sum(axis=0).ravel() % 2).astype(bool)
        f = np.stack((np.stack([a, b, d], axis=1), np.stack([a, d, c], axis=1)), axis=1)
        f[alternate] = np.stack(
            (np.stack([a, b, c], axis=1), np.stack([b, d, c], axis=1)), axis=1
        )[alternate]
        face_sets.append(f.reshape(-1, 3) + k * index.size)
    rest = np.concatenate(blocks)
    short_ids = index[-1 - extra_rows]
    long_ids = index[extra_rows] + index.size
    # Choose punctures on an unchanged fine mesh, retaining both notches in either arm.
    stitch_nodes = [0]
    for count in counts:
        intervals = max(1, round(count / stitch_stride))
        stitch_nodes.extend(
            (
                stitch_nodes[-1]
                + np.rint(np.linspace(0, count, intervals + 1)[1:]).astype(int)
            ).tolist()
        )
    mesh = GarmentMesh(
        ["short", "long"],
        rest,
        np.repeat([0, 1], index.size),
        np.concatenate(face_sets),
        np.repeat([0, 1], len(face_sets[0])),
        {},
        {},
        [np.column_stack([short_ids[stitch_nodes], long_ids[stitch_nodes]])],
        [(("short", 0), ("long", 0), False)],
        spacing,
    )
    lateral = rest[:, 1].copy()
    lateral += np.where(mesh.vertex_panel == 0, -0.5, 0.5)
    # A submillimetre perturbation breaks the flat buckling symmetry before thread closure.
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-0.25, 0.25, (2, 33))
    t = np.linspace(-180, 180, 33)
    z = np.concatenate(
        [np.interp(block[:, 0], t, noise[i]) for i, block in enumerate(blocks)]
    )
    mesh.x = np.column_stack([rest[:, 0], 2.5 + z, lateral])
    if layer_gap:
        mesh.x[mesh.vertex_panel == int(upper == "long"), 1] += layer_gap
    mark_ids = np.cumsum(counts)[:2]
    return mesh, short_ids, long_ids, mark_ids


def set_sewn_metric(mesh, si, li, target, band):
    """Change intrinsic longitudinal lengths in a seam band, keeping area mass and cut geometry."""
    if target == "cut":
        return
    xy = mesh.rest_2d
    common = xy[si, 0] if target == "receiving" else (xy[si, 0] + xy[li, 0]) / 2
    pairs = np.vstack([mesh.edges(), mesh.interior_edge_quads()[:, 2:4]])
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    for side, ids in enumerate((si, li)):
        edges = pairs[mesh.vertex_panel[pairs[:, 0]] == side]
        a, b = edges.T
        active = np.minimum(np.abs(xy[a, 1]), np.abs(xy[b, 1])) < band
        a, b = a[active], b[active]
        dx, dy = (xy[b] - xy[a]).T
        orig = np.hypot(dx, dy)
        knots = xy[ids, 0]
        # The rest metric scales longitudinal distance and leaves transverse distance intact.
        # Split at material marks and at the outer band edge before Gaussian quadrature.
        slopes = np.diff(common) / np.diff(knots)
        slope_changes = np.flatnonzero(~np.isclose(slopes[:-1], slopes[1:])) + 1
        bounds = [np.zeros(len(a)), np.ones(len(a))]
        for x in knots[slope_changes]:
            bounds.append(
                np.clip(
                    np.divide(x - xy[a, 0], dx, out=np.zeros_like(dx), where=dx != 0),
                    0,
                    1,
                )
            )
        for boundary in (-band, 0.0, band):
            bounds.append(
                np.clip(
                    np.divide(
                        boundary - xy[a, 1], dy, out=np.zeros_like(dy), where=dy != 0
                    ),
                    0,
                    1,
                )
            )
        bounds = np.sort(bounds, axis=0)
        dist = np.zeros_like(orig)
        for lo, hi in pairwise(bounds):
            mid, half = (hi + lo) / 2, (hi - lo) / 2
            k = np.searchsorted(knots, xy[a, 0] + mid * dx, side="right") - 1
            uptake = slopes[np.clip(k, 0, len(slopes) - 1)] - 1
            for t in (mid - half / np.sqrt(3), mid + half / np.sqrt(3)):
                scale = 1 + uptake * np.maximum(0, 1 - np.abs(xy[a, 1] + t * dy) / band)
                dist += half * np.hypot(scale * dx, dy)
        for i, j, length, original in zip(a, b, dist, orig, strict=True):
            if abs(length - original) > 1e-9:
                mesh.elastic_lengths_mm[int(i), int(j)] = float(length)


def preform(mesh, short, long, waves):
    """Isometrically bend the long strip until its projected span matches the short strip."""
    if not waves or short == long:
        return
    material = np.linspace(0, long, 8193)
    tangent = np.sin(2 * np.pi * waves * material / long)

    def curve(amplitude):
        angle = amplitude * tangent
        return cumulative_trapezoid(
            np.stack([np.cos(angle), np.sin(angle)], axis=1),
            material,
            axis=0,
            initial=0,
        )

    angle = brentq(lambda value: curve(value)[-1, 0] - short, 0, np.pi / 2)
    shape = curve(angle)
    selected = mesh.vertex_panel == 1
    u = mesh.rest_2d[selected, 0] + long / 2
    mesh.x[selected, 0] = np.interp(u, material, shape[:, 0]) - short / 2
    mesh.x[selected, 1] += np.interp(u, material, shape[:, 1])


def tilted_profile_range(segments):
    """Remove section tilt by linear regression and rotation in the section plane.

    Integrate over the intersected polyline so splitting a triangle leaves the fit unchanged.
    """
    weights = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    if weights.sum() <= 0:
        raise ValueError("Empty section polyline")
    mid = segments.mean(axis=1)
    center = np.average(mid, weights=weights, axis=0)
    centered = mid - center
    delta = segments[:, 1] - segments[:, 0]
    var_x = np.average(centered[:, 0] ** 2 + delta[:, 0] ** 2 / 12, weights=weights)
    if var_x <= 1e-12:
        raise ValueError("Section has no measurable horizontal span")
    cov = np.average(
        centered[:, 0] * centered[:, 1] + delta[:, 0] * delta[:, 1] / 12,
        weights=weights,
    )
    angle = np.arctan(cov / var_x)
    vertical = (segments - center) @ np.array([-np.sin(angle), np.cos(angle)])
    return float(np.ptp(vertical)), float(np.degrees(angle))


def profile(final, faces, short_ids, long_ids):
    seam = (final[short_ids] + final[long_ids]) / 2
    mid = (seam[0] + seam[-1]) / 2
    direction = seam[-1, [0, 2]] - seam[0, [0, 2]]
    axis = direction / np.linalg.norm(direction)
    normal = np.array([-axis[1], axis[0]])
    planar = final[:, [0, 2]] - mid[[0, 2]]
    lateral = planar @ normal
    if np.mean(lateral[np.unique(faces)]) < 0:
        lateral = -lateral
    report = {}
    for gap in (15, 30, 45, 60):
        # Intersect each long-panel triangle with a vertical plane parallel to the end-to-end seam.
        xz = np.column_stack([planar @ axis, final[:, 1]])
        segment = np.empty((len(faces), 2, 2))
        count = np.zeros(len(faces), dtype=int)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ia, ib = faces[:, a], faces[:, b]
            valid = (lateral[ia] <= gap) != (lateral[ib] <= gap)
            i, j = ia[valid], ib[valid]
            frac = (gap - lateral[i]) / (lateral[j] - lateral[i])
            segment[valid, count[valid]] = xz[i] + frac[:, None] * (xz[j] - xz[i])
            count[valid] += 1
        if not np.any(count) or np.any((count != 0) & (count != 2)):
            raise ValueError(f"Section {gap} mm misses the long panel")
        section = segment[count == 2]
        hits = section[:, :, 1]
        height, angle = tilted_profile_range(section)
        report[str(gap)] = {
            "range_mm": float(np.ptp(hits)),
            "peak_above_contact_mm": float(hits.max() - 2.0),
            "detrended_range_mm": height,
            "tilt_deg": angle,
        }
    return report


def planform(points):
    """Fit a minor circular arc through the endpoints of the top-view stitch line."""
    top = points[:, [0, 2]]
    chord = top[-1] - top[0]
    span = np.linalg.norm(chord)
    if span < 1e-6:
        return {"available": False, "chord_mm": float(span)}
    axis = chord / span
    normal = np.array([-axis[1], axis[0]])
    centered = top - (top[0] + top[-1]) / 2
    x, y = centered @ axis, centered @ normal
    half = span / 2
    segments = np.linalg.norm(np.diff(top, axis=0), axis=1)
    weights = (np.r_[segments, 0.0] + np.r_[0.0, segments]) / 2

    def radial_residual(s):
        # Rationalize the distance to the circle so the limit at zero curvature is finite.
        a = half**2 - s**2
        return (
            2
            * (s * (x**2 + y**2 - half**2) + a * y)
            / (np.hypot(2 * s * x, 2 * s * y + a) + half**2 + s**2)
        )

    def energy(s):
        return np.average(radial_residual(s) ** 2, weights=weights)

    fit = minimize_scalar(
        energy, bounds=(-half, half), method="bounded", options={"xatol": 1e-9}
    )
    s = min((0.0, fit.x, -half, half), key=energy)
    k = 2 * s / (half**2 + s**2)
    return {
        "available": True,
        "chord_mm": float(span),
        "sagitta_mm": float(s),
        "signed_curvature_per_mm": float(k),
        "radius_mm": float(1 / abs(k)) if abs(k) > 1e-10 else None,
        "radial_rms_mm": float(np.sqrt(energy(s))),
        "vertical_range_mm": float(np.ptp(points[:, 1])),
    }


def run(args):
    allowance = getattr(args, "allowance_mm", 0.0)
    layer_gap = getattr(args, "layer_gap_mm", 0.0)
    upper = getattr(args, "upper_panel", "short")
    pitch = getattr(args, "stitch_pitch_mm", None)
    stride = getattr(args, "stitch_stride", 1)
    mesh, si, li, marks = strip_mesh(
        args.length,
        args.excess,
        args.mode,
        args.spacing,
        args.seed,
        args.metric_band_mm,
        allowance=allowance,
        layer_gap=layer_gap,
        upper=upper,
        stitch_pitch=pitch,
        stitch_stride=stride,
    )
    set_sewn_metric(mesh, si, li, args.metric, args.metric_band_mm)
    preform(mesh, args.length, args.length + args.excess, args.waves)
    long_faces = mesh.faces[mesh.face_panel == 1]
    if allowance:
        long_faces = long_faces[(mesh.rest_2d[long_faces, 1] >= 0).all(axis=1)]
    initial = profile(mesh.x, long_faces, si, li)
    cfg = XPBDConfig.from_yaml(
        str(args.config),
        fabric="cotton",
        backend=args.backend,
        device="cpu",
        record_every=1000,
    )
    if args.frames:
        cfg.stop_at_static = False
        cfg.frame_cap = args.frames
    if args.iterations:
        cfg.iterations = args.iterations
    assembly = None
    if args.assembly != "free":
        # Both conditions stitch for the same duration and discard velocities on release.
        # Only the short panel's mobility during sewing varies.
        staging = replace(cfg, frame_cap=180, stop_at_static=False)
        pins = (
            np.flatnonzero(mesh.vertex_panel == 0).tolist()
            if args.assembly == "held"
            else None
        )
        sewn = simulate(mesh, Table(), staging, pinned=pins)
        assembly = {
            "mode": args.assembly,
            "drape": sewn.summary(),
            "sections": profile(sewn.final, long_faces, si, li),
            "moving_fraction_last_frame": sewn.history["moving_fraction"][-1],
        }
        mesh.x = sewn.final.copy()
        cfg = replace(
            cfg, sew_ramp_frames=0, zero_gravity_frames=0, gravity_ramp_frames=0
        )
    previous = mesh.x.copy()
    movement = {}

    def track(frame, positions, info):
        nonlocal previous
        delta = positions - previous
        mean = delta.mean(axis=0)
        movement.update(
            centroid_step_mm=float(np.linalg.norm(mean)),
            centered_rms_step_mm=float(
                np.sqrt(np.mean(np.sum((delta - mean) ** 2, axis=1)))
            ),
        )
        previous = positions.copy()

    line = si if args.free_receiving_line else None
    result = simulate(mesh, Table(), cfg, callback=track, free_line=line)
    # Outer intervals between the coupon ends and registered points, in material coordinates.
    left = mesh.rest_2d[li[marks[0]], 0] - mesh.rest_2d[li[0], 0]
    right = mesh.rest_2d[li[-1], 0] - mesh.rest_2d[li[marks[1]], 0]
    out = {
        "length_mm": args.length,
        "excess_mm": args.excess,
        "mode": args.mode,
        "spacing_mm": args.spacing,
        "seed": args.seed,
        **(
            {
                "allowance_mm": allowance,
                "upper_panel": upper,
                "initial_layer_gap_mm": layer_gap,
            }
            if allowance or layer_gap
            else {}
        ),
        "initial_waves": args.waves,
        **(
            {
                "stitch_pitch_mm": pitch,
                "stitch_stride": stride,
                "thread_pairs": len(mesh.seam_pairs[0]),
            }
            if pitch is not None
            else {}
        ),
        "initial_sections": initial,
        "assembly": assembly,
        "metric": args.metric,
        "metric_band_mm": args.metric_band_mm,
        "free_receiving_line": args.free_receiving_line,
        "changed_elastic_lengths": len(mesh.elastic_lengths_mm),
        "last_frame_motion": movement,
        "method": "cotton preset, horizontal support, unpinned panels, sewing-line mesh",
        "mesh_vertices": mesh.n_vertices,
        "mesh_faces": mesh.n_faces,
        "long_outer_intervals_mm": [left, right],
        "drape": result.summary(),
        "termination": result.meta.get("stopped_by"),
        "config": result.config,
    }
    if np.isfinite(result.final).all():
        out["seam_planform"] = planform((result.final[si] + result.final[li]) / 2)
        out["sections"] = profile(result.final, long_faces, si, li)
        out["max_stretch"] = result.strain["long"]["max"]
        out["moving_fraction_last_frame"] = result.history["moving_fraction"][-1]
        out["sewn_arc_mm"] = {
            k: float(np.linalg.norm(np.diff(result.final[ids], axis=0), axis=1).sum())
            for k, ids in (("short", si), ("long", li))
        }
        segments = np.linalg.norm(np.diff(result.final[si], axis=0), axis=1)
        cut_segments = np.linalg.norm(np.diff(mesh.rest_2d[si], axis=0), axis=1)
        out["max_receiving_segment_error_mm"] = float(
            np.max(np.abs(segments - cut_segments))
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--length", type=int, choices=(180, 280), required=True)
    p.add_argument("--excess", type=int, choices=(0, 5, 15, 25), required=True)
    p.add_argument("--mode", choices=("uniform", "marked"), required=True)
    p.add_argument("--backend", choices=("numpy", "warp"), default="warp")
    p.add_argument("--spacing", type=float, default=10.0)
    p.add_argument(
        "--stitch-pitch-mm",
        type=float,
        help="Target receiving-side longitudinal mesh spacing, with both notches fixed.",
    )
    p.add_argument(
        "--stitch-stride",
        type=int,
        default=1,
        help="Approximate longitudinal mesh intervals between consecutive thread ties.",
    )
    p.add_argument(
        "--allowance-mm",
        type=float,
        default=0.0,
        help="Extend each cut strip past its sewing line, keeping the measured side fixed.",
    )
    p.add_argument(
        "--layer-gap-mm",
        type=float,
        default=0.0,
        help="Initial vertical layer separation before thread closure.",
    )
    p.add_argument("--upper-panel", choices=("short", "long"), default="short")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--waves", type=int, choices=(0, 2, 4), default=0)
    p.add_argument("--frames", type=int, default=0)
    p.add_argument("--assembly", choices=("free", "sham", "held"), default="free")
    p.add_argument("--metric", choices=("cut", "receiving", "midpoint"), default="cut")
    p.add_argument("--metric-band-mm", type=float)
    p.add_argument(
        "--free-receiving-line",
        action="store_true",
        help="Preserve short-side segment lengths through relaxation, allowing the line to bend and move",
    )
    p.add_argument("--iterations", type=int, default=0)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if (
        (a.stitch_pitch_mm is not None and a.stitch_pitch_mm <= 0)
        or a.stitch_stride < 1
        or (a.stitch_pitch_mm is None and a.stitch_stride != 1)
    ):
        p.error(
            "Use a positive pitch and stride for the registered puncture-spacing comparison"
        )
    if (
        a.allowance_mm < 0
        or a.layer_gap_mm < 0
        or (a.allowance_mm and not a.layer_gap_mm)
    ):
        p.error(
            "Use nonnegative lengths and separate the initial layers for overlapping allowances"
        )
    if a.metric_band_mm is not None and not 0 < a.metric_band_mm < 100:
        p.error("Expected metric-band width strictly between 0 and 100 mm")
    if a.metric != "cut" and a.metric_band_mm is None:
        p.error("A sewn metric requires a band width")
    if a.spacing <= 0 or a.frames < 0 or a.iterations < 0 or a.out.exists():
        p.error(
            "Expected positive spacing, nonnegative solver settings and a new output"
        )
    result = run(a)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
