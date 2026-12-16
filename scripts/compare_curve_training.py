"""Reconstruct the two training trajectories from completed fits without loading weights."""

import argparse
import csv
import io
import sys
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature


def trajectory(root):
    data = []
    for folder, script, plan in (
        ("curve_assignment_v2", "train_curve_assignment", "curve-assignment-training"),
        ("bounded_centers", "train_bounded_centers", "bounded-centers"),
    ):
        d = root / folder / "full"
        m = read(d / "protocol.json")
        z = read(d / "done.json")
        if not (
            m["code"] == digest(Path(__file__).with_name(script + ".py"))
            and m["helpers"] == signature(m["helpers"])
            and m["plan"] == digest(Path("docs", plan + ".md"))
            and z["source"] == digest(d / "protocol.json")
            and len(z["history"]) == len(z["orders"]) == 18
            and set(z["weights"]) == {"shape", "graph"}
            and all(digest(d / (k + ".pt")) == v for k, v in z["weights"].items())
        ):
            raise ValueError("Changed fit")
        data.append((m, z))
    (original, a), (guarded, b) = data
    if (
        a["small"]
        or guarded["parent"] != original
        or b["orders"] != a["orders"]
        or guarded["probe"] != digest(root / "centroid_probe/all.json")
        or original["paired"] != guarded["paired"]
    ):
        raise ValueError("Unmatched controls")
    for epoch, (left, right) in enumerate(
        zip(a["history"], b["history"], strict=True), 1
    ):
        if (
            left["panels"] != right["panels"]
            or left["panels"] != 109440
            or left["seams"] != right["seams"]
            or left["seams"] != 301662
            or left["steps"] != 313
            or right["designs"] != 10000
        ):
            raise ValueError("Incomplete training")
        for m in ("shape", "graph"):
            for tag, t, peak in (
                ("area", left, left["peak_abs_mm"]),
                ("guard", right, right["peaks"]),
            ):
                diagonal, gap = t["loss"][m][-2:]
                yield {
                    "epoch": epoch,
                    "method": m,
                    "center": tag,
                    "panels": t["panels"],
                    "peak_um": round(1000 * peak[m]),
                    "replacements": t.get("guarded", {}).get(m, ""),
                    "mean_diagonal_um": round(1000 * diagonal),
                    "mean_excess_um": round(1000 * gap) if m == "graph" else "",
                    "active": t["active"] if m == "graph" else "",
                }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--published", action="store_true")
    args = ap.parse_args()
    rows = list(trajectory(args.root))
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    if args.published:
        if Path("reports/curve_training.csv").read_bytes() != s.getvalue().encode(
            "ascii"
        ):
            raise ValueError("Different public results")
        print("verified", len(rows))
    else:
        sys.stdout.write(s.getvalue())
