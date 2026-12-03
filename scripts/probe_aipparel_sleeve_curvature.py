"""Alter one cubic sleeve-cap handle on each registered original for an input-sensitivity test."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

from archived_sleeve_ratio import joins
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json

from sewable.core.pattern import load_garmentcode


def run(a):
    parent = a.input / "input_manifest.json"
    source = json.loads(parent.read_text())
    rows = []
    deltas = []
    for item in source["rows"]:
        if item["mode"] != "intact":
            continue
        src = a.input / item["relative"]
        if digest(src) != item["source_sha256"]:
            raise ValueError("Input changed")
        doc = json.loads(src.read_text())
        pat = load_garmentcode(doc)
        (name, index), torso = joins(pat)[1]["right", "f"]
        case = a.out / src.parent.name
        case.mkdir(parents=True, exist_ok=True)
        changed = deepcopy(doc)
        curve = changed["pattern"]["panels"][name]["edges"][index].get("curvature")
        if (
            not isinstance(curve, dict)
            or curve["type"] != "cubic"
            or doc["properties"]["curvature_coords"] != "relative"
        ):
            deltas.append(
                {
                    "history": item["history"],
                    "rank": item["rank"],
                    "status": "not_relative_cubic",
                }
            )
            continue
        ctrl = curve["params"][1]
        ctrl[1] -= 0.15
        after = load_garmentcode(changed)
        seam = (name, index)
        deltas.append(
            {
                "history": item["history"],
                "rank": item["rank"],
                "before_mm": pat.edge(seam).length(),
                "after_mm": after.edge(seam).length(),
                "change_mm": after.edge(seam).length() - pat.edge(seam).length(),
                "mate_change_mm": after.edge(torso).length() - pat.edge(torso).length(),
            }
        )
        for mode, spec in (("intact", doc), ("changed_handle", changed)):
            dst = case / (mode + ".json")
            record_json(dst, spec)
            rows.append(
                {
                    **item,
                    "mode": mode,
                    "relative": str(dst.relative_to(a.out)),
                    "source_sha256": digest(dst),
                }
            )
    record_json(
        a.out / "input_manifest.json",
        {"registry": source["registry"], "parent": digest(parent), "rows": rows},
    )
    record_json(
        a.out / "measurements.json",
        {"relative_second_handle_normal_delta": -0.15, "measurements": deltas},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    run(p.parse_args())
