"""Compare reference-free repair with archived choices and independently score its actual output."""

import argparse
import json
from pathlib import Path

from calibrate_seam_residuals import training_bands
from export_repair_spec import native_edges
from panel_shape_prior import load_models
from repair_with_seam_evidence import repair
from score_repair_geometry import samples, score
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "records",
        "clean",
        "predictions",
        "expected",
        "prior",
        "bands",
        "dataset",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--view", choices=("clean", "sparse"), required=True)
    p.add_argument("--rule", choices=("model", "length", "equal"), default="model")
    p.add_argument("--limit", type=int, default=488)
    a = p.parse_args()
    if not 1 <= a.limit <= 488:
        p.error("Expected up to 488 post-pilot designs")
    source, clean, preds = (
        by_id(a.records, 500),
        by_id(a.clean, 500),
        by_id(a.predictions),
    )
    rows = json.loads(a.expected.read_text())["cases"]
    if [r["id"] for r in rows] != list(source)[12:] or list(source) != list(clean):
        raise ValueError("Expected the paired post-pilot validation records")
    prior = load_models(a.prior)["conditional"]
    bands = training_bands(a.bands, "keyed")
    exports = set()
    with a.out.open("x", buffering=1) as out:
        for item in rows[: a.limit]:
            k = item["id"]
            geom = source[k]["geometry_text"]
            prediction = preds[k]["text"]
            pat, decision = repair(geom, prediction, a.rule, prior, bands)
            expected = item[a.view]["policies"]["shape_or_calibrated_seam"]
            truth = clean[k]["messages"][-1]["content"][0]["text"]
            raw, oracle, i = text_to_pattern(truth, geometry_text=geom)
            ref, _, j = text_to_pattern(truth, geometry_text=clean[k]["geometry_text"])
            if schema_violations(i + j):
                raise ValueError("Invalid evaluation reference")
            measured = score(pat, ref, samples(raw), oracle)
            if (
                decision["choice"] != expected["choice"]
                or measured["checks_pass"] != expected["checks_pass"]
                or abs(measured["mae_mm"] - expected["mae_mm"]) > 1e-6
            ):
                raise ValueError(
                    f"Replay differs at {k}: {decision}, {measured}, {expected}"
                )
            err = None
            if decision["reason"] not in exports:
                gid = k.split(":")[0]
                batch, body, sid = gid.split("__")
                n = a.dataset / batch / body / sid / (sid + "_specification.json")
                _, err = native_edges(json.loads(n.read_text()), pat)
                exports.add(decision["reason"])
            print(
                json.dumps({"id": k, **decision, "native_roundtrip_mm": err}), file=out
            )


if __name__ == "__main__":
    main()
