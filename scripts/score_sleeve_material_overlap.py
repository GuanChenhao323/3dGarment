"""Compare posed sleeves at common local flat-pattern coordinates inside the sleeve-cap band."""

import argparse
from functools import cache
from pathlib import Path

import igl
import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_exchange_sleeve_surfaces import patches
from score_sleeve_band_normals import normals
from summarize_cold_sleeve_routes import summarize
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table


def flat3(points):
    return np.column_stack((points, np.zeros(len(points))))


def discrepancies(source, target):
    _, vs, fs, xy, posed, si, _ = source
    xt, vt, ft, *_ = target
    values = np.full((len(xy), 2), np.nan)
    points, vertices = flat3(xy), flat3(xt)
    d2, ti, projected = igl.point_mesh_squared_distance(points, vertices, ft)
    use = d2 <= 1e-12
    if not np.any(use):
        return values
    ids = ft[ti[use]]
    ts = vertices[ids]
    bary = igl.barycentric_coordinates(projected[use], ts[:, 0], ts[:, 1], ts[:, 2])
    if not np.isfinite(bary).all() or np.min(bary) < -1e-6:
        raise ValueError("Invalid material interpolation")
    if (
        np.linalg.norm(np.einsum("ij,ijk->ik", bary, ts) - points[use], axis=1).max()
        > 1.1e-6
    ):
        raise ValueError("Flat coordinates no longer coincide")
    target_pos = np.einsum("ij,ijk->ik", bary, vt[ids])
    n1, ok1 = normals(vs, fs)
    n2, ok2 = normals(vt, ft)
    if not (ok1[si[use]].all() and ok2[ti[use]].all()):
        raise ValueError("Degenerate posed material triangle")
    dot = np.abs(np.einsum("ij,ij->i", n1[si[use]], n2[ti[use]]))
    values[use, 0] = np.linalg.norm(posed[use] - target_pos, axis=1)
    values[use, 1] = np.degrees(np.arccos(np.clip(dot, 0, 1)))
    return values


def common_direction(source, targets, side):
    total = covered = 0.0
    sums = np.zeros((len(targets), 2))
    for half in ("f", "b"):
        panel = f"{side}_sleeve_{half}"
        w = source[panel][-1]
        values = np.stack(
            [discrepancies(source[panel], target[panel]) for target in targets]
        )
        valid = np.isfinite(values).all(axis=(0, 2))
        total += w.sum()
        covered += w[valid].sum()
        sums += np.einsum("kij,i->kj", values[:, valid, :], w[valid])
    return covered / total, sums / covered if covered else None


def direction(a, b, side):
    coverage, stats = common_direction(a, [b], side)
    return coverage, None if stats is None else tuple(stats[0])


def run(a):
    root = a.trial
    ledger = read(root / "protocol.json")
    if ledger["cut_routes"] != digest(root / "routes.csv") or ledger[
        "settings"
    ] != digest(root / "release_config.yaml"):
        raise ValueError("Changed registered cut or solver configuration")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "trial": digest(root / "protocol.json"),
            **({"methods_in_order": a.compare_methods} if a.compare_methods else {}),
            "code": digest(Path(__file__)),
            "sampling": digest(
                Path(__file__).with_name("score_exchange_sleeve_surfaces.py")
            ),
            "match": "same numeric XY in corresponding native flat panel in mm; no fit or extrapolation; 50 mm source band in each direction; posed-area weights",
        },
    )
    scale = load_yaml(root / "release_config.yaml")["sim"]["config"]["resolution_scale"]

    @cache
    def get(cut):
        return patches(root / "cuts" / cut, scale, material=True)

    done = (
        {(r["method"], r["stage"]): r for r in summarize(root)}
        if (root / "scores.csv").exists()
        else {}
    )
    rows = []
    for route in table(root / "routes.csv"):
        entry = done.get((route["method"], route["stage"]))
        row = {k: route[k] for k in ("rank", "method", "stage", "paper_mm")}
        row["status"] = "pending"
        for side in ("left", "right"):
            for suffix in ("cand_coverage", "ref_coverage", "position_mm", "plane_deg"):
                row[side + "_" + suffix] = None
        if entry:
            if any(entry[k] != v for k, v in route.items()):
                raise ValueError("Route mismatch")
            row["status"] = "invalid"
            if entry["valid_reference"] == entry["valid_candidate"] == "1":
                row["status"] = "valid"
                cand, ref = get(entry["cut"]), get(entry["reference"])
                for side in ("left", "right"):
                    c, p = direction(cand, ref, side)
                    r, q = direction(ref, cand, side)
                    row[side + "_cand_coverage"], row[side + "_ref_coverage"] = c, r
                    if p is not None and q is not None:
                        row[side + "_position_mm"], row[side + "_plane_deg"] = (
                            np.array(p) + np.array(q)
                        ) / 2
        rows.append(row)
    atomic_table(a.out / "scores.csv", rows)
    if a.matched or a.compare_methods:
        matched = []
        for stage in ("repair", "edit"):
            base, exchange = (
                done[(key, stage)]
                for key in (a.compare_methods or ("base", "exchange"))
            )
            if base["reference"] != exchange["reference"]:
                raise ValueError("Different reference for paired candidates")
            valid = all(
                x["valid_candidate"] == x["valid_reference"] == "1"
                for x in (base, exchange)
            )
            for side in ("left", "right"):
                row = {
                    "rank": base["rank"],
                    "stage": stage,
                    "side": side,
                    "status": "invalid",
                    "coverage": None,
                    "base_mm": None,
                    "exchange_mm": None,
                    "base_deg": None,
                    "exchange_deg": None,
                }
                if valid:
                    coverage, stats = common_direction(
                        get(base["reference"]),
                        [get(base["cut"]), get(exchange["cut"])],
                        side,
                    )
                    row.update(
                        status="overlap" if stats is not None else "disjoint",
                        coverage=coverage,
                    )
                    if stats is not None:
                        (
                            (row["base_mm"], row["base_deg"]),
                            (row["exchange_mm"], row["exchange_deg"]),
                        ) = stats
                matched.append(row)
        atomic_table(a.out / "matched.csv", matched)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("trial", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--matched",
        action="store_true",
        help="Compare both exchange candidates at the same reference quadrature points",
    )
    p.add_argument(
        "--compare-methods",
        nargs=2,
        metavar=("FIRST", "SECOND"),
        help="Compare these registered methods on the same reference material",
    )
    run(p.parse_args())
