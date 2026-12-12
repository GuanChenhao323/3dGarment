"""Separate geometry-source effects from avatar effects using the same two frozen inputs."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read, record_json
from score_stitch_program import checked, reference
from trace_generated_assembly import assemble

from sewable.eval.sewability import t2_from_report
from sewable.gen.schema import text_to_pattern
from sewable.gen.stitch_program import compact
from sewable.pipeline.body import load_obj_body, procedural_body
from sewable.pipeline.xpbd import XPBDConfig


def run(a):
    config = read(a.assembly / "protocol.json")
    if (
        digest(a.cases / "protocol.json") != config["source"]
        or digest(Path(__file__).with_name("trace_generated_assembly.py"))
        != config["code"]
        or digest(Path("sewable/pipeline/xpbd_warp.py")) != config["simulator"]
        or digest(Path("sewable/pipeline/mesh.py")) != config["mesher"]
    ):
        raise ValueError("Configuration changed")
    cfg = XPBDConfig.from_dict(config["config"])
    cases = {k: read(a.cases / f"case_{k:03d}.json") for k in (1, 4)}
    wanted = {x["garment_id"] for x in cases.values()}
    with a.refs.open() as f:
        truth = {
            r["garment_id"]: r for r in map(json.loads, f) if r["garment_id"] in wanted
        }
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "script": digest(Path(__file__)),
            "base": digest(a.assembly / "protocol.json"),
            "avatar": digest(a.avatar),
            "reference": digest(a.refs),
        },
    )
    for name in ("procedural", "mean"):
        body = (
            procedural_body()
            if name == "procedural"
            else load_obj_body(a.avatar, units="auto")
        )
        if not 1500 < body.landmarks["height"] < 2100:
            raise ValueError("Unexpected body scale")
        for k, case in cases.items():
            gt, graph = reference(truth[case["garment_id"]])
            for source in (
                ["reference"] if name == "procedural" else ["reference", "raw"]
            ):
                d = a.out / f"{k:03d}_{name}_{source}"
                if (d / "result.json").exists():
                    if (
                        digest(d / "pattern.npz")
                        != read(d / "result.json")["xpbd"]["sha256"]
                    ):
                        raise ValueError("Changed control geometry")
                    continue
                d.mkdir(exist_ok=True)
                saved = read(a.assembly / f"{k:03d}_raw/source.json")
                if saved["id"] != case["id"]:
                    raise ValueError("Wrong control")
                if source == "reference":
                    p = gt
                    t2 = int(t2_from_report(checked(gt, graph)[0]))
                else:
                    p = text_to_pattern(case["raw"])[0]
                    if json.loads(compact(p.to_json())) != saved["pattern"]:
                        raise ValueError("Changed generated geometry")
                    t2 = int(saved["raw_or_parent_t2"] in ("pass", "warn"))
                record_json(
                    d / "source.json",
                    json.loads(
                        compact(
                            {
                                "id": case["id"],
                                "rank": k,
                                "arm": source,
                                "body": name,
                                "raw_or_parent_t2": "pass" if t2 else "fail",
                                "pattern": p.to_json(),
                            }
                        )
                    ),
                )
                result = assemble(p, body, cfg, config["mesh_mm"], d / "pattern.npz")
                record_json(d / "result.json", json.loads(compact({"xpbd": result})))
                print(
                    k,
                    name,
                    source,
                    t2,
                    result["converged"],
                    result["penetration"],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cases", "refs", "assembly", "avatar", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
