"""Independent intersection counts for the two-design downstream diagnostic."""

import argparse
import csv
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read


def pairs(x, faces):
    from igl.copyleft.cgal import remesh_self_intersections

    if not np.isfinite(x).all():
        raise ValueError("Nonfinite position")
    _, _, hit, _, _ = remesh_self_intersections(
        np.ascontiguousarray(x, dtype=float),
        np.ascontiguousarray(faces, dtype=np.int32),
        detect_only=True,
    )
    return len(hit)


def summarize(path, base, rank, avatar, arm):
    source = read(path / "source.json")
    raw = read(base / "source.json")
    if (
        source["id"],
        source["rank"],
        source["arm"],
        source.get("body", "procedural"),
    ) != (raw["id"], rank, arm, avatar):
        raise ValueError("Mismatched design")
    result = read(path / "result.json")
    xp = result["xpbd"]
    dxf = result.get("dxf", {})
    if digest(path / "pattern.npz") != xp["sha256"] or (
        dxf and digest(path / "pattern.dxf") != dxf["sha256"]
    ):
        raise ValueError("Changed artifact")
    with np.load(path / "pattern.npz") as z:
        if arm in ("raw", "reference") and avatar == "mean":
            if source["pattern"] != raw["pattern"]:
                raise ValueError("Input changed across bodies")
            with np.load(base / "pattern.npz") as first:
                for key in ("faces", "start", "rest"):
                    if not np.array_equal(z[key], first[key]):
                        raise ValueError("Remeshed across bodies")
        frames = list(z["frames"])
        if (
            xp["frames_simulated"] != 240
            or frames[-1] != 239
            or xp["stopped_by"] != "frame_cap"
        ):
            raise ValueError("Incomplete trace")
        f = z["faces"]
        start, end = z["start"], z["final"]
        counts = {
            f"pairs_f{i}": pairs(z["history"][frames.index(i)], f) for i in (0, 40, 60)
        }
        return dict(
            rank=rank,
            avatar=avatar,
            arm=arm,
            t2_or_parent=source["raw_or_parent_t2"],
            dxf_pass=int(dxf["pass"]) if dxf else "",
            dxf_max_mm=dxf.get("max_deviation_mm", ""),
            warnings=len(dxf["warnings"]) if dxf else "",
            initial_inside=xp["initial_inside"],
            pairs_start=pairs(start, f),
            **counts,
            pairs_final=pairs(end, f),
            crossing_edges=xp["penetration"]["self_intersecting_edges"],
            gap_start_mm=xp["initial_seam_mean_mm"],
            gap_end_mm=xp["seam_alignment_mean_mm"],
            gap_max_mm=xp["seam_alignment_max_mm"],
            p95_strain=xp["p95_abs_strain"],
            peak_y_end_mm=float(end[:, 1].max()),
            drop_mean_mm=float(start[:, 1].mean() - end[:, 1].mean()),
            ever_static=int(xp["converged"]),
        )


def run(original, controls):
    if read(controls / "protocol.json")["base"] != digest(original / "protocol.json"):
        raise ValueError("Wrong control protocol")
    rows = []
    for rank in (1, 4):
        raw = original / f"{rank:03d}_raw"
        ref = controls / f"{rank:03d}_procedural_reference"
        for arm in ["raw", "equal", "predicted"] + (["edit"] if rank == 1 else []):
            rows.append(
                summarize(original / f"{rank:03d}_{arm}", raw, rank, "procedural", arm)
            )
        rows.append(summarize(ref, raw, rank, "procedural", "reference"))
        for arm, base in (("reference", ref), ("raw", raw)):
            rows.append(
                summarize(controls / f"{rank:03d}_mean_{arm}", base, rank, "mean", arm)
            )
    with (original / "rollup.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "controls"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
