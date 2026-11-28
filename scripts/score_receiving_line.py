"""Compare registered muslin coupon simulations with the six published straight-seam heights."""

import argparse
import json
from pathlib import Path

# Lee, Park and Lee (2023), Figs. 6–7 and accompanying text. Approximate heights in mm.
PHYSICAL_HEIGHT = {180: {5: 5, 15: 10, 25: 15}, 280: {5: 5, 15: 5, 25: 10}}


def read(path, length, excess, line):
    result = json.loads(path.read_text())
    if (
        result["length_mm"] != length
        or result["excess_mm"] != excess
        or result["mode"] != "marked"
        or result["metric"] != "cut"
        or result["metric_band_mm"] != 8
        or result["initial_waves"] != 0
        or result["assembly"] is not None
        or result.get("free_receiving_line", False) != line
    ):
        raise ValueError(f"Wrong condition in {path}")
    return result


def metrics(result):
    grade = result["drape"]
    return {
        "stopped_by": result["termination"],
        "frames": grade["frames_simulated"],
        "last_moving_fraction": result["moving_fraction_last_frame"],
        "height_15_mm": result["sections"]["15"]["range_mm"],
        "short_arc_error_mm": result["sewn_arc_mm"]["short"] - result["length_mm"],
        "max_segment_error_mm": result.get("max_receiving_segment_error_mm"),
        "seam_gap_max_mm": grade["seam_alignment_max_mm"],
        "self_intersecting_edges": grade["penetration"]["self_intersecting_edges"],
        "penetration": grade["penetration"],
    }


def compare(base, line):
    for k in (
        "config",
        "spacing_mm",
        "seed",
        "initial_sections",
        "mesh_vertices",
        "mesh_faces",
    ):
        if base[k] != line[k]:
            raise ValueError(f"Paired simulations differ on {k}")
    length, excess = base["length_mm"], base["excess_mm"]
    target = PHYSICAL_HEIGHT[length].get(excess)
    return {
        "length_mm": length,
        "excess_mm": excess,
        "physical_height_approx_mm": target,
        "control": metrics(base),
        "line": metrics(line),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archived", "study", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--refinement", action="store_true")
    mode.add_argument("--detrended", action="store_true")
    a = p.parse_args()
    results = []
    if a.refinement:
        for h in (10, 5):
            for length in PHYSICAL_HEIGHT:
                path = a.study / "refinement" / f"L{length}_E25_h{h}"
                base, line = [
                    read(Path(f"{path}_{k}.json"), length, 25, k == "line")
                    for k in ("control", "line")
                ]
                if base["spacing_mm"] != h or base["config"]["iterations"] != 4:
                    raise ValueError("Different resolution or iteration count")
                results.append({"spacing_mm": h, **compare(base, line)})
    else:
        for length, physical in PHYSICAL_HEIGHT.items():
            for excess in (0, *physical):
                stem = f"L{length}_E{excess}"
                base = read(a.archived / (stem + "_cut.json"), length, excess, False)
                line = read(a.study / (stem + "_line.json"), length, excess, True)
                if base["spacing_mm"] != 10 or base["config"]["iterations"] != 1:
                    raise ValueError("Different resolution or iteration count")
                if length == 180 and excess in (0, 25):
                    repeat = read(
                        a.study / (stem + "_control.json"), length, excess, False
                    )
                    for key in (
                        "config",
                        "sections",
                        "sewn_arc_mm",
                        "termination",
                        "moving_fraction_last_frame",
                    ):
                        if repeat[key] != base[key]:
                            raise ValueError(
                                f"Archived control did not reproduce on {key}"
                            )
                entry = compare(base, line)
                if a.detrended:
                    for name, old in (("control", base), ("line", line)):
                        replay = read(
                            a.study / "detrended" / f"{stem}_{name}.json",
                            length,
                            excess,
                            name == "line",
                        )
                        for key in (
                            "config",
                            "sewn_arc_mm",
                            "termination",
                            "moving_fraction_last_frame",
                        ):
                            if replay[key] != old[key]:
                                raise ValueError("Replayed trajectory differs")
                        profile = replay["sections"]["15"]
                        if (
                            abs(profile["range_mm"] - old["sections"]["15"]["range_mm"])
                            > 1e-6
                        ):
                            raise ValueError(
                                "Different vertical section before removing tilt"
                            )
                        entry[name].update(
                            detrended_height_15_mm=profile["detrended_range_mm"],
                            tilt_degrees=profile["tilt_deg"],
                        )
                results.append(entry)
    with a.out.open("x") as out:
        json.dump(results, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
