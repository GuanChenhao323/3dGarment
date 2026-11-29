"""Trace previously unmeasurable sleeve joins through the native rest-metric intervention."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from drape_restored_caps import digest, material
from prepare_recovered_drapes import record_json
from trace_alternative_material_edges import distance


def run(a):
    study = json.loads((a.control / "summary.json").read_text())
    pre = json.loads((a.variants / "preflight.json").read_text())
    cfg = (
        digest(a.config),
        yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"],
    )
    rows = {}
    for gid, pf in pre.items():
        if gid + "/mixture" not in study:
            continue
        sid = gid.split("__")[-1]
        edges = [tuple(e) for e in pf["raw"]["target"]]
        clean = json.loads((a.baseline / sid / "pristine/result.json").read_text())
        if clean["protocol"]["spec_sha256"] != pf["pristine"]["sha256"]:
            raise ValueError("Different pristine CAD")
        ref = material(clean, cfg, edges)
        cad = json.loads((a.repairs / (sid + "_broad.json")).read_text())
        indices = cad["arms"]["mixture"]["recovered"]
        case = {}
        for mode in ("metric_projection", "face_chart"):
            values = {}
            for arm in ("raw", "mixture"):
                name = study[gid + "/" + arm].get("same_geometry_as", arm)
                rec = json.loads(
                    (a.control / sid / name / mode / "result.json").read_text()
                )
                if (
                    rec["protocol"]["spec_sha256"] != pf[arm]["sha256"]
                    or rec["protocol"]["policy"] != mode
                ):
                    raise ValueError("Different CAD or numerical treatment")
                if rec.get("failure"):
                    continue
                chords = material(rec, cfg, edges)
                values[arm] = [distance(v, r) for v, r in zip(chords, ref)]
            item = {"chord_error": values, "recovered_2d": indices}
            if len(values) == 2:
                delta = (
                    (np.array(values["mixture"]) - values["raw"])
                    .reshape(4, 2)
                    .mean(axis=1)
                )
                item["delta_by_join"] = delta.tolist()
                item["delta_on_recovered"] = [float(delta[i]) for i in indices]
            case[mode] = item
        rows[gid] = case
    record_json(
        a.out,
        {
            "control": digest(a.control / "summary.json"),
            "source": digest(Path(__file__)),
            "cases": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("control", "variants", "baseline", "repairs", "config", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
