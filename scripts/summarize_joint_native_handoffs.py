"""Collect scalar results from the registered joint handoffs without reading any garment assets."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory


def collect(root, entries, count, keys, source="scores.csv"):
    rows = []
    seen = set()
    columns = None
    for directory, group in entries:
        with (root / directory / source).open(newline="") as f:
            reader = csv.DictReader(f)
            if columns is None:
                columns = reader.fieldnames
            if columns != reader.fieldnames:
                raise ValueError(f"Columns changed in {directory}")
            part = list(reader)
        expected = count[directory] if isinstance(count, dict) else count
        if len(part) != expected:
            raise ValueError(f"Incomplete table in {directory}")
        for raw in part:
            row = {"group": group, **raw} if group is not None else raw
            key = (group, *(row[k] for k in keys))
            if key in seen:
                raise ValueError(f"Duplicate observation {key}")
            seen.add(key)
            rows.append(row)
    return rows


def save(folder, name, rows):
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / name
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        path.replace(folder / name)


def run(a):
    names = ("development", "n2_lower", "n2_upper", "n3_lower", "n3_upper")
    sources = [
        ("sample_0", "followup"),
        ("sample_2", "initial"),
        ("sample_3", "initial"),
    ]
    keys = ("rank", "source_edition", "receipt", "side", "mode", "stage")
    sizes = {"initial": 6, "followup": 6, "tail": 1, "fifth": 44}
    results = {
        "joint_native_handoffs.csv": collect(
            a.joint,
            [(n, n) for n in names],
            112,
            ("received_edition", "source_edition", "receipt", "side", "method"),
        ),
        "joint_waistband_edits.csv": collect(a.waistband, sources, 48, keys),
        "joint_waistband_style_edits.csv": collect(a.style, sources, 16, keys),
        "joint_waistband_released.csv": collect(
            a.released, [(n, n) for n in sizes], sizes, ("rank",)
        ),
        "joint_waistband_weld.csv": collect(
            a.weld, [("", None)], 96, ("stage", "method", "panel"), "welded.csv"
        ),
        "joint_native_message_bounds.csv": collect(
            a.grid,
            [
                ("sample_0", "initial"),
                ("sample_2", "followup"),
                ("sample_5", "followup"),
            ],
            68,
            ("rank", "source_edition", "side", "index"),
        ),
    }
    if a.component is not None:
        results["joint_waistband_component_edits.csv"] = collect(
            a.component, sources, 16, keys
        )
    if a.midpoints is not None:
        results["joint_native_midpoints.csv"] = collect(
            a.midpoints,
            [("", None)],
            192,
            ("source_edition", "side", "interval", "method"),
        )
    a.out.mkdir(exist_ok=True, parents=True)
    for name, rows in results.items():
        save(a.out, name, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("joint", "waistband", "style", "released", "weld", "grid", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--component", type=Path)
    p.add_argument("--midpoints", type=Path)
    run(p.parse_args())
