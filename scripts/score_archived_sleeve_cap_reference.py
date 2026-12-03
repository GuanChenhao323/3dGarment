"""Measure completed trials against one registered, opposite-start sleeve-cap reference."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from drape_adaptive_sleeve_handoff import curves
from drape_length_mark_sleeves import clean
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from score_released_routed_seams import curve_distance
from test_shared_sleeve_reach_families import save


def run(a):
    proto = read(a.drapes / "protocol.json")
    config = a.drapes / "release_config.yaml"
    assert digest(config) == proto["config"]
    context = SimpleNamespace(
        out=a.drapes, resolution=load_yaml(config)["sim"]["config"]["resolution_scale"]
    )

    def archived(method, start):
        (path,) = (a.drapes / method).glob("*_specification.json")
        assert digest(path) == proto["cuts"][method]
        return curves(path, start, context, None, True)

    ref, rq = archived(a.reference, 1 - a.start)
    rows = []
    for method in proto["cuts"]:
        tr, q = archived(method, a.start)
        vals = [
            curve_distance(tr[k], ref[k]) for k in ("right_sleeve_f", "left_sleeve_f")
        ]
        rows.append(
            {
                "method": method,
                "start": a.start,
                "reference": a.reference,
                "reference_start": 1 - a.start,
                "ref_self": rq["self_collisions"],
                "ref_body": rq["body_collisions"],
                "clean_pair": int(clean(q) and clean(rq)),
                "self_count": q["self_collisions"],
                "body": q["body_collisions"],
                "right_mm": vals[0],
                "left_mm": vals[1],
                "mean_mm": sum(vals) / 2,
            }
        )
    save(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("drapes", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reference", choices=("source", "alternative"), required=True)
    p.add_argument("--start", choices=(0, 1), type=int, required=True)
    run(p.parse_args())
