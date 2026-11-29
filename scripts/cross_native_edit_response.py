"""Cross the repaired or clean starting outline with either absolute CAD edit displacement."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from export_repair_spec import native_edges
from prepare_recovered_drapes import record_json

from sewable.core.pattern import load_garmentcode

BASES = ("reference", "promotion")
METHODS = tuple(f"{base}_base_{motion}_motion" for base in BASES for motion in BASES)


def transplant(base, first, second):
    trial = base.copy()
    if set(base.panels) != set(first.panels) or set(base.panels) != set(second.panels):
        raise ValueError("Different panel sets in native response")
    for name, panel in trial.panels.items():
        a, b = first.panels[name], second.panels[name]
        if panel.endpoints != a.endpoints or a.endpoints != b.endpoints:
            raise ValueError("Different native edge topology")
        panel.vertices += b.vertices - a.vertices
        for target, left, right in zip(panel.edges, a.edges, b.edges, strict=True):
            if not target.kind == left.kind == right.kind:
                raise ValueError("Different native curve types")
            for i, (x, y) in enumerate(zip(left.pts, right.pts, strict=True)):
                target.pts[i] = target.pts[i] + (y - x)
            if target.kind == "arc":
                for key in ("large_arc", "center_side"):
                    if (
                        not getattr(target, key)
                        == getattr(left, key)
                        == getattr(right, key)
                    ):
                        raise ValueError("Changed arc flags")
                target.radius += right.radius - left.radius
                if target.radius <= 0 or target.radius * 2 + 1e-8 < target.chord():
                    raise ValueError("Infeasible transferred arc")
        panel.sync_edges()
    return trial


def prepare(a):
    ids = (a.study / "ids.txt").read_text().splitlines()
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected distinct eligible garments")
    for gid in ids:
        sid = gid.split("__")[-1]
        spec = sid + "_specification.json"
        case = a.study / sid
        documents, patterns, exports = {}, {}, {}
        for source in BASES:
            for step in (0, 5):
                zone = case / f"{source}_{step}"
                doc = json.loads((zone / spec).read_text())
                documents[source, step] = doc
                patterns[source, step] = load_garmentcode(doc)
                exports[source, step] = json.loads((zone / "export.json").read_text())
        responses = {}
        origin = documents["reference", 0]
        for doc in documents.values():
            if (
                doc["pattern"]["stitches"] != origin["pattern"]["stitches"]
                or doc["properties"] != origin["properties"]
            ):
                raise ValueError("Changed stitch assembly or units")
            for name, panel in doc["pattern"]["panels"].items():
                ref = origin["pattern"]["panels"][name]
                if any(panel.get(k) != ref.get(k) for k in ("translation", "rotation")):
                    raise ValueError("Changed panel placement")
        for base in BASES:
            for motion in BASES:
                method = f"{base}_base_{motion}_motion"
                for step in (0, 5):
                    out = a.out / sid / f"{method}_{step}"
                    out.mkdir(parents=True, exist_ok=True)
                    if base == motion or step == 0:
                        doc = documents[base, step]
                    else:
                        crossed = transplant(
                            patterns[base, 0], patterns[motion, 0], patterns[motion, 5]
                        )
                        doc, _ = native_edges(documents[base, 0], crossed)
                    record_json(out / spec, doc)
                    info = {
                        **exports[base, step],
                        "method": method,
                        "motion_source": motion,
                    }
                    for key in ("id", "short", "long", "stitch"):
                        if info[key] != exports[motion, step][key]:
                            raise ValueError(
                                "The two interventions address different seams"
                            )
                    record_json(out / "export.json", info)
                    pat = load_garmentcode(doc)
                    responses[method, step] = np.concatenate(
                        [
                            [edge.point(t) for t in np.linspace(0, 1, 11)]
                            for name in sorted(pat.panels)
                            for edge in pat.panels[name].edges
                        ]
                    )
        native = responses["reference_base_reference_motion", 0]
        predicted = responses["promotion_base_promotion_motion", 0]
        deltas = {m: responses[m, 5] - responses[m, 0] for m in METHODS}

        def rms(x):
            return float(np.sqrt(np.mean(np.sum(x**2, axis=1))))

        record_json(
            a.out / sid / "outline.json",
            {
                "landmarks": len(native),
                "zero_outline_rms_mm": rms(native - predicted),
                "edit_displacement_rms_difference_mm": rms(
                    deltas[METHODS[0]] - deltas[METHODS[-1]]
                ),
                "motion_roundtrip_rms_mm": [
                    rms(deltas[METHODS[0]] - deltas[METHODS[2]]),
                    rms(deltas[METHODS[1]] - deltas[METHODS[3]]),
                ],
            },
        )
    roster = a.out / "ids.txt"
    content = (a.study / "ids.txt").read_bytes()
    if roster.exists() and roster.read_bytes() != content:
        raise ValueError("Changed crossed study roster")
    if not roster.exists():
        roster.write_bytes(content)


def score(a):
    import yaml
    from trace_panel_edit_neighborhood import garment

    config = (
        hashlib.sha256(a.config.read_bytes()).hexdigest(),
        yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"],
    )
    for gid in (a.out / "ids.txt").read_text().splitlines():
        row = garment(
            a.out,
            a.study / "repeat",
            gid,
            METHODS,
            config,
            reference_results=a.study / "simulations",
        )
        record_json(a.out / gid.split("__")[-1] / "crossed_neighborhood.json", row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "score"))
    for key in ("study", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--config", type=Path)
    a = p.parse_args()
    if a.action == "score" and not a.config:
        p.error("Scoring requires the native simulation configuration.")
    (prepare if a.action == "prepare" else score)(a)
