"""Register paired asymmetric and symmetric sleeves for downstream repair and edit tests."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import oriented_lengths
from prepare_recovered_drapes import record_json
from transfer_sleeve_witnesses import cap_edges


def register(a):
    study = json.loads(a.audit.read_text())
    group = {r["id"]: r["asymmetry"] for r in study["rows"] if r["view"] == "clean"}
    clean = selected_rows(a.clean, None, set(group))
    features = {}
    for rid, r in clean.items():
        geo = json.loads(r["geometry_text"])
        edges = cap_edges(geo)
        role = min(
            edges, key=lambda k: hashlib.sha256(json.dumps([rid, k]).encode()).digest()
        )
        lengths = oriented_lengths(geo)
        features[rid] = (
            role,
            len(geo["panels"]),
            len(geo["stitches"]),
            lengths[edges[role]][1],
        )
    unused = {rid for rid, val in group.items() if not val}
    targets = sorted(
        [rid for rid, val in group.items() if val],
        key=lambda s: hashlib.sha256(s.encode()).digest(),
    )
    pairs = []
    for rid in targets:
        role, panels, stitches, length = features[rid]

        def distance(control):
            r, p, s, l = features[control]
            return (
                r != role,
                abs(p - panels),
                abs(s - stitches),
                abs(l - length),
                control,
            )

        control = min(unused, key=distance)
        pairs.append(
            {
                "asymmetric": rid,
                "symmetric": control,
                "same_role": features[control][0] == role,
                "panel_count_difference": abs(features[control][1] - panels),
                "short_length_difference_mm": abs(features[control][3] - length),
            }
        )
        unused.remove(control)
    ids = [rid for pair in pairs for rid in (pair["asymmetric"], pair["symmetric"])]
    record_json(
        a.out,
        {
            "ids": ids,
            "pairs": pairs,
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "audit": hashlib.sha256(a.audit.read_bytes()).hexdigest(),
            "selection": "all material asymmetries and one clean-geometry-matched symmetric draft without replacement",
            "endpoint": "target recovery, all initially valid seams retained, all untouched boundary samples within 1 mm, paired clean input preserved; report by program stratum and view",
            "arms": [
                "original",
                "median_other_three",
                "median_all_four",
                "shared_model",
                "separate_model",
                "mixture_model",
            ],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("audit", "clean", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    register(p.parse_args())
