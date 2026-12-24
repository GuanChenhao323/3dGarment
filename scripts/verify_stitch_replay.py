"""Verify the original eight development inputs against their archived projections and grades."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from project_stitch_program import grade, project, score

from sewable.core.constraints import ConstraintGraph
from sewable.core.pattern import Pattern
from sewable.gen.stitch_program import compact


def verify(q, refs):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for archive verification")
    p = q / "validation8"
    d = q / "score_validation8"
    assert (
        score.digest(p / "inputs.json")
        == "a8af2d5f3908d4e0452d4d722c303196bc27dfa29debd95385517b9d8af4f19d"
    )
    prot = score.read(d / "protocol.json")
    assert score.digest(refs) == prot["reference"]
    assert (
        score.digest(d / "scores.csv")
        == "a184f38bbcf85eded6d939474bfd62bfd1ad69277a73ac3de12faebbbd2fd3fd"
    )
    m = score.read(p / "inputs.json")
    assert m["split"] == "val" and len(m["cases"]) == 8
    wanted = {x["garment_id"] for x in m["cases"]}
    with refs.open() as records:
        truth = {
            r["garment_id"]: r
            for r in map(json.loads, records)
            if r["garment_id"] in wanted
        }
    with (d / "scores.csv").open() as f:
        scores = {(r["arm"], int(r["rank"]), r["method"]): r for r in csv.DictReader(f)}
    counts = Counter()
    for i, arm in enumerate(["geometry", "program"]):
        cfg, texts = score.collect(p, arm, m)
        assert (
            cfg == prot[arm]
            and hashlib.sha256(compact(texts).encode()).hexdigest() == prot["texts"][i]
        )
        for item, t in zip(m["cases"], texts, strict=True):
            rank = item["rank"]
            ref = truth[item["garment_id"]]
            assert (
                ref["split"] == "val"
                and ref["design_id"] == item["design_id"]
                and ref["images"] == item["images"]
            )
            archived = score.read(d / f"{arm}_{rank:04d}.json")
            try:
                files, _ = project(t, arm)
            except score.ERRORS as exc:
                assert (
                    scores[arm, rank, "raw"]["status"] == "generation_rejected"
                    and "invalid" in archived
                ), (rank, arm, type(exc).__name__)
                counts[arm + "_reject"] += 1
                continue
            rows = grade(t, arm, files, score.reference(ref))
            assert len(rows) == 2 + i
            for key, row in rows.items():
                orig = scores[arm, rank, key]
                for k, v in row.items():
                    assert orig[k] == ("" if v is None else str(v)), (arm, rank, key, k)
                f = json.loads(
                    json.dumps(files[key + ".pattern.json"], allow_nan=False)
                )
                if key != "raw":
                    g = ConstraintGraph.from_json(
                        json.loads(
                            json.dumps(
                                files[key + ".constraints.json"], allow_nan=False
                            )
                        )
                    )
                    assert not g.validate_against(Pattern.from_json(f))
                    counts["sidecars"] += 1
                f["stitches"] = files["raw.pattern.json"]["stitches"]
                assert f == archived["arms"][key]["pattern"], (arm, rank, key)
                counts["rows"] += 1
            counts[arm + "_accepted"] += 1

    assert counts == {
        "geometry_reject": 6,
        "program_reject": 6,
        "geometry_accepted": 2,
        "program_accepted": 2,
        "rows": 10,
        "sidecars": 6,
    }
    return dict(counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("refs", type=Path)
    args = cli.parse_args()
    print(verify(args.root, args.refs))
