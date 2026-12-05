"""Combine completed cold-assembly routes with their native and independent quality checks."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def panel_contacts(mesh, registered, expected):
    import igl
    from inspect_matched_cap_drape_contacts import intersections
    from localize_sleeve_damage import digest

    if digest(mesh) != registered["mesh"]:
        raise ValueError("Cold mesh differs from the saved assembly")
    vertices, faces = igl.read_triangle_mesh(str(mesh))
    labels = mesh.with_name(mesh.stem + "_segmentation.txt").read_text().splitlines()
    counts = intersections(vertices, faces, labels)
    if (
        counts["triangle_pairs"] != expected
        or sum(counts["by_panel"].values()) != expected
    ):
        raise ValueError(
            "Panel localization disagrees with the independent contact count"
        )
    return json.dumps(counts["by_panel"], sort_keys=True)


def summarize(folder, localize=False):
    rows = read(folder / "scores.csv")
    assemblies = {r["cut"]: r for r in read(folder / "assemblies.csv")}
    output = []
    groups = {}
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
            if localize:
                quality["cloth_by_panel"] = None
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
                if localize:
                    if row[field] not in groups:
                        registered = json.loads(
                            (
                                folder / "cuts" / row[field] / "0/registered.json"
                            ).read_text()
                        )
                        groups[row[field]] = panel_contacts(
                            Path(d["final_mesh"]),
                            registered,
                            int(counters["cloth_pairs"]),
                        )
                    quality["cloth_by_panel"] = groups[row[field]]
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
    p.add_argument(
        "--localize",
        action="store_true",
        help="Verify each registered mesh and attribute intersecting pairs to panels.",
    )
    args = p.parse_args()
    rows = summarize(args.assembly, args.localize)
    if not rows:
        p.error("No completed comparison")
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        result = Path(tmp) / "scalar.csv"
        with result.open("w", newline="", encoding="utf-8") as stream:
            w = csv.DictWriter(stream, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        result.replace(args.out)
