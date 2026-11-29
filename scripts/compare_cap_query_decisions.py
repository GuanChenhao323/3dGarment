"""Join simulated and generator decisions by the target image and registered garment."""

import argparse
from pathlib import Path

from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read


def run(a):
    images = read(a.images / "summary.json")
    methods = {}
    hashes = {}
    for q in a.generator:
        protocol = read(q / "protocol.json")
        scores = read(q / "results.json")
        if (
            protocol["images"] != digest(a.images / "summary.json")
            or scores["registration"] != digest(q / "protocol.json")
            or set(scores["cases"]) != set(images)
        ):
            raise ValueError("Inputs and registered images must match exactly")
        name = protocol["input"]
        if name in methods:
            raise ValueError("Duplicate input layout")
        methods[name] = scores["cases"]
        hashes[name] = digest(q / "results.json")
    cases = {}
    for gid, group in images.items():
        rows = {}
        for kind in ("plain", "gather"):
            for i in range(2):
                key = kind + str(i)
                row = {name: m[gid][key]["correct"] == 4 for name, m in methods.items()}
                for metric in ("visible_cloth", "luminance", "gradient"):
                    # A query succeeds only when both independent candidate repeats agree.
                    row[metric] = all(
                        group["margins"].get(f"{key}_vs_{j}", {}).get(metric, 0) > 0
                        for j in range(2)
                    )
                rows[key] = row
        cases[gid] = rows
    names = list(methods) + ["visible_cloth", "luminance", "gradient"]
    totals = {}
    for name in names:
        totals[name] = {
            "all_four_queries": sum(
                all(row[name] for row in g.values()) for g in cases.values()
            ),
            **{
                kind: sum(
                    row[name]
                    for g in cases.values()
                    for k, row in g.items()
                    if k.startswith(kind)
                )
                for kind in ("plain", "gather")
            },
        }
    record_json(
        a.out,
        {
            "source": digest(Path(__file__)),
            "images": digest(a.images / "summary.json"),
            "generators": hashes,
            "garments": len(images),
            "totals": totals,
            "cases": cases,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--generator", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
