"""Rematch contours and stitches after the endpoint stage, keeping semantic scoring separate."""

import argparse
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from predict_stitch_program import digest, read, record_json
from score_given_incidence import bad
from score_stitch_program import parse_output, reference
from summarize_visual_mates import write

from sewable.eval import metrics
from sewable.gen.stitch_program import compact


def evaluate(obj, trace, truth, gt):
    q = parse_output(compact(obj), "geometry")[0]
    for k, v in trace["vertices"].items():
        q.panels[k].vertices[:] = np.asarray(v, float)
        q.panels[k].sync_edges()
    if sorted(bad(q, truth)) != trace["after"]:
        raise ValueError("Endpoint reconstruction disagrees with named scoring")
    mapping = metrics.panel_iou_cd(q, gt)
    f = metrics.stitch_f1(q, gt, matching=mapping)
    values = (mapping["iou_mean"], f["f1"], mapping["cd_mm_mean"])
    if not np.isfinite(values).all():
        raise ValueError("Undefined metric")
    return {
        "iou_ppm": round(1e6 * values[0]),
        "f1_ppm": round(1e6 * values[1]),
        "cd_um": round(1000 * values[2]),
    }


def run(paired, refs, study, grading, panels, score, out, pilot):
    m = read(score / "protocol.json")
    source = paired / "geometry.val.jsonl"
    if (
        digest(refs) != m["refs"]
        or digest(panels / "protocol.json") != m["draw"]
        or digest(source) != read(paired / "paired.json")["val"]["geometry"]["sha256"]
        or digest(study / "draw/predictions.json")
        != read(study / "draw/protocol.json")["predictions"]
        or digest(grading / "cases.csv") != read(panels / "protocol.json")["grading"]
    ):
        raise ValueError("Changed cohort")
    ranks = read(panels / "protocol.json")["ranks"]
    if len(set(ranks)) != 111:
        raise ValueError("Wrong population")
    if pilot:
        ranks = ranks[:4]
    cases = list(records(source))
    ids = {cases[i - 1]["garment_id"] for i in ranks}
    lookup = {x["garment_id"]: x for x in records(refs) if x["garment_id"] in ids}
    inputs = read(study / "draw/predictions.json")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "score": digest(score / "protocol.json"),
            "metrics": digest(Path(metrics.__file__)),
            "code": digest(Path(__file__)),
        },
    )
    table = []
    for pos, i in enumerate(ranks, 1):
        name = f"case_{i:03d}.json"
        raw = inputs[i - 1]
        ref = lookup[cases[i - 1]["garment_id"]]
        orig = read(grading / name)
        scored = read(score / name)
        cand = read(panels / name)
        if (
            i != raw["rank"]
            or i != orig["meta"]["rank"]
            or ref["split"] != "val"
            or ref["images"] != cases[i - 1]["images"]
            or scored["source"] != digest(panels / name)
        ):
            raise ValueError("Wrong design")
        target = out / name
        source_hash = [
            digest(score / name),
            digest(grading / name),
            digest(study / "draw/protocol.json"),
        ]
        if not target.exists():
            gt = reference(ref)[0]
            block = []
            for r in scored["rows"]:
                mode, method = r["mode"], r["method"]
                row = {
                    "rank": i,
                    "mode": mode,
                    "method": method,
                    "valid": r["valid"],
                    "iou_ppm": 0,
                    "f1_ppm": 0,
                    "cd_um": 0,
                }
                if r["valid"]:
                    obj = (
                        raw["geometry"]
                        if mode == "independent"
                        else cand["variants"][method]["geometry"]
                    )
                    row.update(
                        evaluate(
                            obj,
                            scored["trace"][mode + "_" + method],
                            orig["trace"]["declarations"],
                            gt,
                        )
                    )
                block.append(row)
            record_json(target, {"source": source_hash, "rows": block})
        value = read(target)
        if value["source"] != source_hash or len(value["rows"]) != 8:
            raise ValueError("Changed scores")
        table.extend(value["rows"])
        if pos % 10 == 0:
            print(pos, flush=True)
    write(out / ("pilot.csv" if pilot else "shapes.csv"), table)
    print("complete", len(table))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("paired", "refs", "study", "grading", "panels", "score", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--pilot", action="store_true")
    run(**vars(parser.parse_args()))
