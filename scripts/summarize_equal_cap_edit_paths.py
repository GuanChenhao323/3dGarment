"""Join flat errors, registered seam distances and whole-garment validity across a complete edit."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

HISTORIES = ("source", "alternative")
METHODS = (*HISTORIES, "common_receipt", "restored_source", "restored_alternative")
STEPS = ("repair", "edit")


def index(path, keys, expected):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    items = {tuple(r[k] for k in keys): r for r in rows}
    if len(items) != len(rows) or items.keys() != expected:
        raise ValueError(f"Incomplete or duplicated conditions: {path}")
    return items


def run(flat, quality, scores, out):
    pairs = {(s, m, h) for s in STEPS for m in METHODS for h in HISTORIES}
    keys = ("step", "method", "target")
    flat = index(flat, keys, pairs)
    drape = index(scores, keys, pairs)
    q = index(quality, keys[:2], {k[:2] for k in pairs})
    for k, row in q.items():
        fields = (
            "cloth_pairs",
            "solver_self",
            "solver_body",
            "avatar_pairs",
            "inside_vertices",
        )
        valid = (
            int(row["static"]) == 1
            and int(row["oriented_closed"]) == 1
            and all(int(row[v]) == 0 for v in fields)
        )
        if int(row["clean"]) != valid:
            raise ValueError("Quality flags disagree")
    rows = []
    for h in HISTORIES:
        other = next(x for x in HISTORIES if x != h)
        for condition, m in (
            ("target", h),
            ("no_record", "common_receipt"),
            ("matching_record", "restored_" + h),
            ("opposite_record", "restored_" + other),
        ):
            valid_path = True
            flat_path = True
            for s in STEPS:
                k = s, m, h
                geo = flat[k]
                obs = drape[k]
                valid = int(q[s, m]["clean"]) * int(q[s, h]["clean"])
                if (
                    valid != int(obs["valid_pair"])
                    or abs(float(geo["actual_edit_mm"]) - 20) > 1e-5
                ):
                    raise ValueError("Archived registration differs")
                valid_path &= bool(valid)
                flat_path &= bool(int(geo["full"]))
                direct = drape[s, "common_receipt", h]
                rows.append(
                    {
                        "history": h,
                        "condition": condition,
                        "step": s,
                        "method": m,
                        "flat_contour_mm": geo["sleeve_mm"],
                        "flat_full": geo["full"],
                        "cap_mm": obs["cap_mm"],
                        "hem_mm": obs["hem_mm"],
                        "valid_pair": valid,
                        "all_3d_stages_valid": int(valid_path),
                        "flat_and_3d_path_valid": int(flat_path and valid_path),
                        "valid_vs_no_record": int(valid and int(direct["valid_pair"])),
                        "cap_change_from_no_record_mm": float(obs["cap_mm"])
                        - float(direct["cap_mm"]),
                        "hem_change_from_no_record_mm": float(obs["hem_mm"])
                        - float(direct["hem_mm"]),
                    }
                )
    with TemporaryDirectory(dir=out.parent) as tmp:
        p = Path(tmp) / "summary.csv"
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        p.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("flat", "quality", "scores", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    run(a.flat, a.quality, a.scores, a.output)
