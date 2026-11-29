"""Follow the observed displacement switch through archived mesh and paired edit trials."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json


def run(a):
    p = json.loads((a.trace / "protocol.json").read_text())
    g, c = (json.loads((d / "protocol.json").read_text()) for d in (a.gate, a.clean))
    if (
        g["weights"] != p["weights"]
        or g["weights"] != c["weights"]
        or c["damage"] != g["clean"]
        or g["threshold_mm"] != c["threshold_mm"]
    ):
        raise ValueError("Unmatched traces")
    if a.native_arm and any(meta.get("treated_arm") != a.native_arm for meta in (g, c)):
        raise ValueError("Native treatment differs from the archived gate")
    totals = defaultdict(Counter)
    rows = []
    for gid in p["ids"]:
        rid = gid + ":geo2con"
        fname = hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json"
        src = json.loads((a.trace / (gid.split("__")[-1] + ".json")).read_text())
        gate, clean = (json.loads((d / fname).read_text()) for d in (a.gate, a.clean))
        if src["id"] != gid or gate["id"] != rid or clean["id"] != rid:
            raise ValueError("Unexpected garment")
        entry = {"id": gid, "active": gate["active"], "target": src["pair"], "arms": {}}
        selections = (
            ("old", "hard_generator"),
            ("guarded", "generator"),
            ("otherwise_old", "generator" if gate["active"] else "hard_generator"),
            ("otherwise_raw", "generator" if gate["active"] else "raw"),
        )
        if a.native_arm:
            selections = (("otherwise_old", a.native_arm),)
        for arm, variant in selections:
            v = src["arms"][variant]
            gm, cm = gate["arms"][arm], clean["arms"][arm]
            if gm["lost"] != v["lost"] or not np.isclose(gm["mae"], v["mae"]):
                raise ValueError("Selected repaired draft differs from native study")
            ok = v["mesh"]["success"]
            clean_ok = cm["lost"] == 0 and cm["untouched_over_1mm"] == 0
            values = {"mesh": ok, "clean_retained": clean_ok}
            if src["pair"]:
                edits = v.get("edit", [])
                pair_ok = len(edits) == 2 and all(
                    t["accepted"] and t["program_pass"] and t["meets"] for t in edits
                )
                joint = bool(v["target_pass"] and not v["lost"] and ok and pair_ok)
                values.update(
                    eligible=True,
                    target=v["target_pass"],
                    paired_edit=pair_ok,
                    repair_mesh_edit=joint,
                    with_clean_twin=joint and clean_ok,
                )
            totals[arm].update(values)
            entry["arms"][arm] = {"selected": variant, "cad": v["spec"], **values}
        rows.append(entry)
    record_json(
        a.out,
        {
            "n": len(rows),
            "totals": {k: dict(v) for k, v in totals.items()},
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("trace", "gate", "clean", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--native-arm")
    run(p.parse_args())
