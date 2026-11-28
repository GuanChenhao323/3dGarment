"""Carry identical native edit simulations into a second matched 12-garment study."""

import argparse
import hashlib
import json
from pathlib import Path

from prepare_recovered_drapes import record_json
from run_paired_drape import EDIT_ARMS
from trace_sparse_repairs import by_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "study", "config", "edits"):
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    if a.source.resolve() == a.study.resolve():
        p.error("Expected separate reference and candidate studies")
    ids = (a.study / "ids.txt").read_text().splitlines()
    if (
        len(set(ids)) != 12
        or len(ids) != 12
        or ids != (a.source / "ids.txt").read_text().splitlines()
    ):
        raise ValueError("Expected the same twelve garments in the original order")
    cfg = hashlib.sha256(a.config.read_bytes()).hexdigest()
    edits = {rule: by_id(a.edits / f"{rule}_324.jsonl") for rule in ("model", "length")}
    if any(len(rows) != 324 for rows in edits.values()):
        raise ValueError("Expected the full paired 2D edit archives")
    manifest = {"reused": [], "new": []}
    for gid in ids:
        sid = gid.split("__")[-1]
        for arm in EDIT_ARMS:
            sub = Path(sid, arm)
            spec = sub / (sid + "_specification.json")
            old = (a.source / spec).read_bytes()
            src = a.source / "simulations" / sub / "result.json"
            r = json.loads(src.read_text())
            protocol = {
                "id": gid,
                "arm": arm,
                "config_sha256": cfg,
                "spec_sha256": hashlib.sha256(old).hexdigest(),
            }
            if protocol != r["protocol"]:
                raise ValueError(f"Archived simulation inputs differ at {src}")
            export = json.loads((a.study / sub / "export.json").read_text())
            if "localized" in arm:
                rule, _, delta = arm.split("_")
                row = edits[rule][gid + ":geo2con"]
                trial = row["arms"].get("localized", {})
                edit = trial.get("edit", {})
                if (
                    row.get("shape_prior") != "conditional"
                    or export["repair_then_edit"] != trial.get("repair_then_edit")
                    or export["propagated"] != edit.get("propagated", False)
                    or export["edit_accepted"]
                    != edit.get(delta, {}).get("accepted", False)
                ):
                    raise ValueError(
                        f"Exported condition differs from the 2D repair/edit archive at {sub}"
                    )
            for field in (
                "id",
                "method",
                "delta_mm",
                "stitch",
                "factor",
                "short",
                "long",
                "input_short_mm",
            ):
                if export[field] != r["export"][field]:
                    raise ValueError(f"Changed edit request or stitch at {sub}/{field}")
            if (a.study / spec).read_bytes() != old:
                if "localized" not in arm:
                    raise ValueError(
                        f"Unchanged reference or bounded control differs at {sub}"
                    )
                manifest["new"].append([gid, arm])
                continue
            if not r.get("failure") and not Path(r["drape"]["final_mesh"]).is_file():
                raise FileNotFoundError(r["drape"]["final_mesh"])
            dest = a.study / "simulations" / sub
            dest.mkdir(parents=True, exist_ok=True)
            # An alias in the original study can name a different geometry in the new study.
            # Keep the exact archived mesh path as the authority for this arm.
            r.pop("same_geometry_as", None)
            record_json(
                dest / "result.json",
                {**r, "export": export, "reused_result": str(src.resolve())},
            )
            manifest["reused"].append([gid, arm])
    record_json(a.study / "reused.json", manifest)
    print({k: len(v) for k, v in manifest.items()})


if __name__ == "__main__":
    main()
