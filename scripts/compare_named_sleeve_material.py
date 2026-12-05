"""Compare two registered cold-assembly routes on identical reference material samples."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_exchange_sleeve_surfaces import patches
from score_sleeve_material_overlap import common_direction
from summarize_cold_sleeve_routes import summarize
from test_published_single_gather_edits import atomic_table


def run(a):
    root = a.trial
    protocol = read(root / "protocol.json")
    if protocol["cut_routes"] != digest(root / "routes.csv") or protocol[
        "settings"
    ] != digest(root / "release_config.yaml"):
        raise ValueError("Changed native trial")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "trial": digest(root / "protocol.json"),
            "code": digest(Path(__file__)),
            "score": digest(
                Path(__file__).with_name("score_sleeve_material_overlap.py")
            ),
            "methods_in_order": a.methods,
            "sampling": "common reference material quadrature; both routes must be contact-clean",
        },
    )
    resolution = load_yaml(root / "release_config.yaml")["sim"]["config"][
        "resolution_scale"
    ]
    done = {(r["method"], r["stage"]): r for r in summarize(root)}
    rows = []
    for stage in ("repair", "edit"):
        first, second = (done[m, stage] for m in a.methods)
        if first["reference"] != second["reference"]:
            raise ValueError("Different reference cuts")
        ok = all(
            r["valid_candidate"] == r["valid_reference"] == "1" for r in (first, second)
        )
        if ok:
            ref, base, exchange = [
                patches(root / "cuts" / k, resolution, material=True)
                for k in (first["reference"], first["cut"], second["cut"])
            ]
        for side in ("left", "right"):
            cover, stats = (
                common_direction(ref, [base, exchange], side) if ok else (None, None)
            )
            rows.append(
                {
                    "rank": first["rank"],
                    "stage": stage,
                    "side": side,
                    "status": "overlap"
                    if stats is not None
                    else "disjoint"
                    if ok
                    else "invalid",
                    "coverage": cover,
                    "base_mm": stats[0, 0] if stats is not None else None,
                    "exchange_mm": stats[1, 0] if stats is not None else None,
                    "base_deg": stats[0, 1] if stats is not None else None,
                    "exchange_deg": stats[1, 1] if stats is not None else None,
                }
            )
    atomic_table(a.out / "matched.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("methods", nargs=2)
    run(p.parse_args())
