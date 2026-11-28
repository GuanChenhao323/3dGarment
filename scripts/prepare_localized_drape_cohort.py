"""Prepare localized repair drapes on the same 36 designs, reusing identical native runs."""

import argparse
import hashlib
import json
from pathlib import Path

from calibrate_seam_residuals import training_bands
from compare_visible_repairs import full_prediction
from export_repair_spec import native_edges
from localize_seam_repairs import localized
from prepare_recovered_drapes import record_json
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern


def link(source, dest):
    if dest.exists():
        if dest.resolve() != source.resolve():
            raise ValueError(f"Conflicting cohort link {dest}")
    else:
        dest.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("original", "records", "predictions", "dataset", "config", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument(
        "--bands",
        type=Path,
        help="Use calibrated motion weights instead of uniform weights",
    )
    ap.add_argument("--archived", type=Path, nargs="+", required=True)
    args = ap.parse_args()
    base = args.original
    manifest = json.loads((base / "metrics.json").read_text())
    ids = (base / "ids.txt").read_text().splitlines()
    if len(set(ids)) != 36 or [r["id"] for r in manifest["cases"]] != ids:
        raise ValueError("Incomplete original cohort")
    predictions = by_id(args.predictions)
    records = by_id(args.records, 500)
    cache = {}
    for f in args.archived:
        for gid, r in by_id(f).items():
            if gid in cache:
                raise ValueError("Overlapping archived solves")
            cache[gid] = r["arms"]["group_l1_0.98"]
    bands = (
        training_bands(args.bands, "keyed", include_zero=False) if args.bands else None
    )
    config_hash = hashlib.sha256(args.config.read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    for file in ("ids.txt", "selection.json"):
        link(base / file, args.out / file)
    for gid in ids:
        batch, body, sid = gid.split("__")
        rid = gid + ":geo2con"
        name = sid + "_specification.json"
        native = args.dataset / batch / body / sid / name
        case = args.out / sid
        (case / "model").mkdir(parents=True, exist_ok=True)
        for arm in ("raw", "length"):
            link(base / sid / arm, case / arm)
        saved = cache[rid]
        meta = {"id": gid, "method": "model", "decision": "raw"}
        if not saved["feasible"]:
            link(base / sid / "raw" / name, case / "model" / name)
        else:
            r = records[rid]
            geo = r["geometry_text"]
            predicted = full_prediction(
                predictions[rid]["text"], json.loads(geo)["stitches"], "model"
            )
            pat, g, issues = text_to_pattern(json.dumps(predicted), geometry_text=geo)
            if schema_violations(issues):
                raise ValueError("Previously feasible model graph no longer decodes")
            mobility = (r, "calibrated", bands) if bands is not None else None
            repaired, info = localized(pat, g, "group_l1", 0.98, mobility=mobility)
            if (
                not info["feasible"]
                or abs(info["max_move_mm"] - saved["max_move_mm"]) > 1e-5
            ):
                raise ValueError(
                    "Previously feasible localized solve did not reproduce"
                )
            spec, err = native_edges(json.loads(native.read_text()), repaired)
            record_json(case / "model" / name, spec)
            meta.update(
                decision="calibrated_localized" if bands is not None else "localized",
                roundtrip_max_mm=err,
            )
        record_json(case / "model" / "export.json", meta)
        old = {}
        for arm in ("native", "raw", "model", "length"):
            src = base / "simulations" / sid / arm / "result.json"
            result = json.loads(src.read_text())
            ref = result["protocol"]
            if (ref["id"], ref["arm"], ref["config_sha256"]) != (gid, arm, config_hash):
                raise ValueError(
                    "Existing body, arm or simulation configuration differs"
                )
            old.setdefault(ref["spec_sha256"], (arm, result))
        for arm in ("native", "raw", "model", "length"):
            specfile = native if arm == "native" else case / arm / name
            sig = hashlib.sha256(specfile.read_bytes()).hexdigest()
            if sig not in old:
                if arm != "model":
                    raise ValueError("Comparator geometry changed")
                continue
            source, old_result = old[sig]
            res = {
                **old_result,
                "protocol": {**old_result["protocol"], "arm": arm},
                "reused_original_arm": source,
            }
            res.pop("same_geometry_as", None)
            if arm != "native":
                res["export"] = json.loads((case / arm / "export.json").read_text())
            out = args.out / "simulations" / sid / arm
            out.mkdir(parents=True, exist_ok=True)
            record_json(out / "result.json", res)


if __name__ == "__main__":
    main()
