"""Trace the same 0-to-5 mm edit from panel boundaries to independently simulated seam displacement."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from native_stitch_indices import load_indexed_native
from run_paired_drape import EDIT_METHODS
from score_drape_cohort import paired
from score_repair_geometry import samples


def fields(study, row):
    gid = row["id"]
    sid = gid.split("__")[-1]
    motions = {}
    template = None
    for method in EDIT_METHODS:
        trials = []
        for delta in (0, 5):
            dest = study / sid / f"{method}_{delta}"
            meta = json.loads((dest / "export.json").read_text())
            if (meta["id"], meta["method"], meta["delta_mm"]) != (gid, method, delta):
                raise ValueError("Mismatched edit condition")
            p, native = load_indexed_native(dest / (sid + "_specification.json"))
            refs = (tuple(meta["short"]), tuple(meta["long"]))
            st = native[meta["stitch"]]
            if {st.a, st.b} != set(refs):
                raise ValueError("Exported 2D edge and native 3D stitch disagree")
            topology = tuple(
                (k, tuple(map(tuple, p.panels[k].endpoints))) for k in sorted(p.panels)
            )
            desc = (
                topology,
                refs,
                meta["stitch"],
                meta["factor"],
                meta["input_short_mm"],
            )
            if template is None:
                template = desc
            if desc != template:
                raise ValueError("Edit domain or request changed")
            target = np.array(
                [p.edge(ref).point(t) for ref in refs for t in np.linspace(0, 1, 32)]
            )
            trials.append((samples(p), target))
        motions[method] = [b - a for a, b in zip(*trials, strict=True)]
    result = {}
    for method in EDIT_METHODS[1:]:
        boundary, edges = [
            d - ref
            for d, ref in zip(motions[method], motions["reference"], strict=True)
        ]
        result[method] = {
            "boundary_response_rms_mm": float(
                np.sqrt(np.mean((boundary**2).sum(axis=1)))
            ),
            "target_response_rms_mm": float(np.sqrt(np.mean((edges**2).sum(axis=1)))),
            "centered_drape_rms_mm": row.get("components", {})
            .get("centered", {})
            .get("methods", {})
            .get(method),
        }
    return {"id": gid, "methods": result}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "components", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    source = json.loads(a.components.read_text())["cases"]
    ids = (a.study / "ids.txt").read_text().splitlines()
    if [r["id"] for r in source] != ids or len(set(ids)) != 12:
        raise ValueError("Mismatched edit cohort")
    cases = [fields(a.study, r) for r in source]
    summary = {}
    for kind in ("bounded", "localized"):
        m, q = "model_" + kind, "length_" + kind
        stats = {}
        for field in (
            "boundary_response_rms_mm",
            "target_response_rms_mm",
            "centered_drape_rms_mm",
        ):
            both = [
                r["methods"]
                for r in cases
                if all(r["methods"][k][field] is not None for k in (m, q))
            ]
            stats[field] = paired(
                [v[m][field] for v in both], [v[q][field] for v in both]
            )
        concordance = Counter()
        for r in cases:
            v = r["methods"]
            if any(v[k]["centered_drape_rms_mm"] is None for k in (m, q)):
                continue
            signs = []
            for field in ("target_response_rms_mm", "centered_drape_rms_mm"):
                diff = v[m][field] - v[q][field]
                signs.append(
                    "tie" if abs(diff) <= 1e-6 else ("model" if diff < 0 else "length")
                )
            concordance["/".join(signs)] += 1
        stats["lower_error_2d_target_then_3d_centered"] = concordance
        summary[kind] = stats
    with a.out.open("x") as out:
        json.dump({"summary": summary, "cases": cases}, out, indent=2)


if __name__ == "__main__":
    main()
