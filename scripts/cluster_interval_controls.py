"""Retain each target contour family in full and reselect the strongest length control."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_closure_support import codes
from cluster_ease_sweep import group_effect
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from seam_fragments import signature

ROOTS = ("grade_prevalence_control", "evaluate_ease_count")
FIELDS = (
    "joint",
    "joint_exact",
    "n_correct",
    "plain_three",
    "ease_three",
    "other_three",
    "modal_three",
)


def run(paired, refs, roots, out, first):
    meta, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, ROOTS, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[0]["inputs"][:4] != meta[1]["inputs"][:4]
        or any(m["refs"] != digest(refs) for m in meta)
    ):
        raise ValueError("Incompatible controls")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[0]["helpers"],
                **meta[1]["helpers"],
                **signature(
                    (
                        *ROOTS,
                        "audit_closure_support",
                        "cluster_ease_sweep",
                        "stitch_topology",
                    )
                ),
            },
            "inputs": [digest(p / "all/done.json") for p in roots],
            "paired": digest(paired / "paired.json"),
            "refs": digest(refs),
        },
    )
    pilot = {} if first else inputs(out, "first", "cluster_interval_controls")[1]
    stamp = digest(out / "protocol.json")
    seq = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        a, b = [checked(p, v, i) for p, v in zip(roots, h, strict=True)]
        if a["input"][:4] != b["input"][:4] or any(
            a["scores"][m] != b["scores"][m] for m in ("interval", "measured")
        ):
            raise ValueError("Unpaired inputs")
        row = {
            "rank": i,
            "input": [v[f] for v in h],
            "source": stamp,
            "keys": codes(json.loads(ref["geometry_text"])),
            "values": {
                k: [a["scores"][m][k] for m in ("interval", "measured", "count")]
                + [b["scores"]["count"][k]]
                for k in FIELDS
            },
        }
        # Contour keys contain tuples. Match their JSON array representation on replay.
        row = json.loads(json.dumps(row))
        record_json(out / f, row)
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Pilot changed")
        seq.append(row)
    result = []
    for scope in ("design", "exact", "runs"):
        groups = [r["rank"] if scope == "design" else r["keys"][scope] for r in seq]
        for k in FIELDS:
            stats = group_effect(groups, np.array([r["values"][k] for r in seq]))
            best = ("measured", "all_counts", "ease_count")[stats.pop("minimum")]
            result.append({"support": scope, "metric": k, "best": best, **stats})
    finish(out, "first" if first else "all", files, {"control.csv": result})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paired", type=Path)
    ap.add_argument("refs", type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
