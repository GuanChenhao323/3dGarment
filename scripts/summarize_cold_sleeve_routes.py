"""Combine completed cold-assembly routes with their native and independent quality checks."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(folder):
    rows = read(folder / "scores.csv")
    assemblies = {r["cut"]: r for r in read(folder / "assemblies.csv")}
    output = []
    for row in rows:
        result = row.copy()
        for name, field in (("candidate", "cut"), ("reference", "reference")):
            assembly = assemblies[row[field]]
            if row["valid_" + name] != assembly["valid"]:
                raise ValueError("Different route and assembly validity")
            counters = {
                k: assembly[k]
                for k in ("cloth_pairs", "avatar_pairs", "inside_vertices")
            }
            quality = dict(static=None, solver_self=None, solver_body=None)
            if int(assembly["completed"]):
                d = json.loads(
                    (folder / "cuts" / row[field] / "0/drape.json").read_text()
                )
                quality.update(
                    static=int(d["static"]),
                    solver_self=d["self_collisions"],
                    solver_body=d["body_collisions"],
                )
                valid = (
                    quality["static"]
                    and quality["solver_self"] == quality["solver_body"] == 0
                    and all(int(v) == 0 for v in counters.values())
                )
                if bool(int(assembly["valid"])) != bool(valid):
                    raise ValueError("Cold validity disagrees with recorded contacts")
            result.update(
                {f"{name}_{k}": v for k, v in {**counters, **quality}.items()}
            )
        paired = int(row["valid_candidate"]) and int(row["valid_reference"])
        if any(bool(row[k]) != bool(paired) for k in ("left_cap_mm", "right_cap_mm")):
            raise ValueError(
                "Cap distance reported for an inadmissible route or missing for a valid pair"
            )
        output.append(result)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assembly", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = summarize(args.assembly)
    if not rows:
        p.error("No completed comparison")
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        result = Path(tmp) / "scalar.csv"
        with result.open("w", newline="", encoding="utf-8") as stream:
            w = csv.DictWriter(stream, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        result.replace(args.out)
