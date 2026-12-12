"""Validate public E0 aggregate tables without using any research data or ML packages."""

from itertools import product
from pathlib import Path

from check_visual_tables import load

ARCHIVE = (
    "raw",
    "equal",
    "blind_geometry",
    "blind_program",
    "visual_geometry",
    "visual_program",
    "declared",
)
MODES = (
    "image",
    "self",
    "all_peers",
    "geometry_peers",
    "program_peers",
    "geometry_shared",
    "program_shared",
)
KINDS = ("oriented", "reverse", "false_equal", "false_ease", "missed", "other")
METRICS = ("t2", "strict", "directed", "exact_directed", "iou", "f1")
SIZES = {"total": 453, "unseen": 92}


def check(folder):
    archive = load(folder / "visual_archive_summary_453.csv", ("support", "method"))
    contrasts = load(
        folder / "visual_archive_contrasts_453.csv", ("support", "baseline", "metric")
    )
    summary = {
        k[0]: v
        for k, v in load(folder / "bound_amount_summary_453.csv", ("method",)).items()
    }
    changes = load(
        folder / "bound_amount_contrasts_453.csv", ("method", "baseline", "metric")
    )
    attr = load(folder / "bound_amount_attribution_453.csv", ("method", "kind"))
    if (
        set(archive) != set(product(SIZES, ARCHIVE))
        or set(summary) != set(MODES)
        or set(attr) != set(product(MODES, KINDS))
        or set(contrasts)
        != set(product(SIZES, set(ARCHIVE) - {"visual_program"}, METRICS))
    ):
        raise ValueError("Missing arm")
    for (s, m), r in archive.items():
        raw = archive[s, "raw"]
        if (
            r["n"] != SIZES[s]
            or any(r[k] != raw[k] for k in ("matched", "gather", "complete", "cd_n"))
            or r["max_um"] > 10000
            or r["solver_failed"]
            or r["over"] != raw["over"] - r["fixed"] + r["harmed"]
            or not 0 <= r["exact_directed"] <= r["directed"] <= r["complete"] <= r["n"]
            or not 0 <= r["strict"] <= min(r["complete"], r["t2"])
        ):
            raise ValueError("Archive accounting")
    for (s, m, k), r in contrasts.items():
        a, b = archive[s, "visual_program"], archive[s, m]
        if r["n"] != SIZES[s] or r["gain"] + r["loss"] > r["n"]:
            raise ValueError("Archive denominator")
        if k in ("iou", "f1"):
            if abs(a[k + "_ppm"] - b[k + "_ppm"] - r["delta_ppm"]) > 1:
                raise ValueError("Inconsistent shape effect")
        elif (
            a[k] - b[k] != r["gain"] - r["loss"]
            or round((a[k] - b[k]) * 1e6 / r["n"]) != r["delta_ppm"]
        ):
            raise ValueError("Wrong paired verdict")
    visual = archive["total", "visual_program"]
    if (
        any(
            summary["image"][k] != visual[k]
            for k in (
                "matched",
                "gather",
                "complete",
                "t2",
                "strict",
                "directed",
                "exact_directed",
                "over",
                "fixed",
                "harmed",
            )
        )
        or visual["gather_correct"] != summary["image"]["eligible"]
    ):
        raise ValueError("Inconsistent image baseline")
    for m, r in summary.items():
        if (
            r["n"] != 453
            or r["solver_failed"]
            or r["max_um"] > 10000
            or r["close"] > r["eligible"]
            or r["before"] != archive["total", "raw"]["over"]
            or r["eligible"] != attr[m, "oriented"]["n"]
            or r["matched"] != sum(attr[m, k]["n"] for k in KINDS)
        ):
            raise ValueError("Invalid intervention")
        for k in KINDS:
            a = attr[m, k]
            ref = attr["image", k]
            if (
                a["n"] != ref["n"]
                or a["before"] != ref["before"]
                or a["over"] != a["before"] - a["fixed"] + a["harmed"]
                or a["over"] != ref["over"] - a["removed"] + a["added"]
            ):
                raise ValueError("Wrong error attribution")
        for k in ("over", "fixed", "harmed"):
            if r[k] != sum(attr[m, v][k] for v in KINDS) or r["gather_" + k] != sum(
                attr[m, v][k] for v in ("oriented", "reverse", "missed")
            ):
                raise ValueError("Incorrect strata")
    pairs = (
        {(m, "image") for m in MODES[1:]}
        | {(m, "self") for m in MODES[2:]}
        | {("program_shared", "geometry_shared")}
    )
    keys = (
        "close",
        "over",
        "gather_over",
        "fixed",
        "harmed",
        "t2",
        "strict",
        "directed",
    )
    if set(changes) != {(a, b, k) for a, b in pairs for k in keys}:
        raise ValueError("Incomplete comparison")
    for (a, b, k), r in changes.items():
        if (
            r["n"] != (summary[a]["eligible_n"] if k == "close" else 453)
            or r["positive"] + r["negative"] > r["n"]
        ):
            raise ValueError("Invalid comparison cohort")
        if k != "close" and r["delta_ppm"] != round(
            (summary[a][k] - summary[b][k]) * 1e6 / 453
        ):
            raise ValueError("Inconsistent paired counts")
    print(
        "Verified",
        sum(map(len, (archive, contrasts, summary, changes, attr))),
        "aggregate rows across five tables",
    )


if __name__ == "__main__":
    check(Path(__file__).resolve().parents[1] / "reports")
