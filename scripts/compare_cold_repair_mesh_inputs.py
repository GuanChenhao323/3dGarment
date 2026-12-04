"""Compare native pattern specifications and the actual remeshed solver inputs."""
import argparse
import csv
from pathlib import Path
import json


def compare_values(reference, candidate):
    differing_numbers = []
    structural_differences = 0
    pending = [(reference, candidate)]
    while pending:
        a, b = pending.pop()
        if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
            pending.extend((a[k], b[k]) for k in a)
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            pending.extend(zip(a, b))
        elif a != b:
            if type(a) in (float, int) and type(b) in (float, int):
                differing_numbers.append(abs(a - b))
            else:
                structural_differences += 1
    return len(differing_numbers), max(differing_numbers, default=0), structural_differences


def rounded_values(value, digits):
    if isinstance(value, dict):
        return {k: rounded_values(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded_values(v, digits) for v in value]
    if isinstance(value, float):
        return round(value, digits)
    return value


def only(paths):
    path, = paths
    return path


def inspect_mesh(folder):
    mesh = only((folder / "0").rglob("*_boxmesh.obj"))
    counts = {"v": 0, "f": 0}
    with mesh.open() as stream:
        for line in stream:
            tag = line.partition(" ")[0]
            if tag in counts:
                counts[tag] += 1
    return counts


def run(assembly, out):
    with (assembly / "scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    result = []
    for row in rows:
        key = (row["reference"], row["cut"])
        if key in seen:
            continue
        seen.add(key)
        folders = [assembly / "cuts" / name for name in key]
        a, b = [json.loads(only(p.glob("*_specification.json")).read_text()) for p in folders]
        count, largest, structural = compare_values(a, b)
        ref, cut = map(inspect_mesh, folders)
        result.append(dict(rank=row["rank"], reference=key[0], cut=key[1],
                           changed_numbers=count, max_numeric_delta=largest,
                           structural_differences=structural,
                           same_at_twelve_decimals=int(rounded_values(a, 12) == rounded_values(b, 12)),
                           ref_box_vertices=ref["v"],
                           cut_box_vertices=cut["v"], ref_box_faces=ref["f"], cut_box_faces=cut["f"]))
    if result:
        with out.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=result[0])
            writer.writeheader()
            writer.writerows(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assembly", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.assembly, args.out)
