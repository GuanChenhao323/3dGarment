"""Compare the same validation references on the same procedural avatar, mesh and XPBD settings."""

import argparse
import json
from pathlib import Path

import numpy as np
from assemble_image_edits import ARMS, row, verify
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from summarize_visual_mates import write
from trace_generated_assembly import assemble

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.xpbd import XPBDConfig


def physical(k, arm, folder, result):
    result_row = row(k, arm, result)
    result_row.pop("dxf_pass")
    result_row.pop("edit_pass")
    if "error" in result:
        return {
            **result_row,
            "vertical_drop_mm": "",
            "highest_y_mm": "",
            "below_zero": "",
        }
    archive = folder / "pattern.npz"
    if digest(archive) != result["xpbd"]["sha256"]:
        raise ValueError("Changed archive")
    with np.load(archive, allow_pickle=False) as data:
        start, final = data["start"][:, 1], data["final"][:, 1]
        return {
            **result_row,
            "vertical_drop_mm": round(float(start.mean() - final.mean())),
            "highest_y_mm": round(float(final.max())),
            "below_zero": int(final.max() < 0),
        }


def run(paired, refs, edits, simulation, out, pilot):
    cfg = read(simulation / "protocol.json")
    if (
        cfg["input"] != digest(edits / "protocol.json")
        or cfg["ranks"] != read(edits / "protocol.json")["xpbd"]
        or cfg["mesh_mm"] != 25
        or cfg["avatar"] != "procedural"
        or len(cfg["ranks"]) != 2
        or any(
            digest(Path("sewable/pipeline") / (k + ".py")) != v
            for k, v in cfg["components"].items()
        )
    ):
        raise ValueError("Changed simulation protocol")
    data = cohort(paired, refs)
    xpbd = XPBDConfig.from_dict(cfg["config"])
    body = procedural_body()
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "reference": digest(refs),
            "paired": digest(paired / "paired.json"),
            "simulation": digest(simulation / "protocol.json"),
        },
    )
    table = []
    for k, i in enumerate(cfg["ranks"], 1):
        if pilot and k > 1:
            break
        case = out / f"{i:03d}_reference"
        case.mkdir(exist_ok=True)
        dst = case / "result.json"
        p = reference(data[i - 1])[0]
        if not dst.exists():
            meta = {"dxf_pass": None, "edit_pass": None}
            try:
                archive = case / "pattern.npz"
                meta["xpbd"] = assemble(p, body, xpbd, 25.0, archive)
                meta["hits"] = verify(p, archive, xpbd)
            except (ArithmeticError, RuntimeError, ValueError) as e:
                meta["error"] = str(e)
            record_json(dst, json.loads(compact(meta)))
        info = read(dst)
        table.append(physical(k, "reference", case, info))
        for arm in ARMS:
            name = f"{i:03d}_{arm}"
            result = read(simulation / name / "result.json")
            if result["source"] != digest(edits / name / "result.json"):
                raise ValueError("Changed edit")
            table.append(physical(k, arm, simulation / name, result))
        print(k, "reference", table[-4]["frames"], table[-4]["below_zero"], flush=True)
    write(out / ("pilot.csv" if pilot else "summary.csv"), table)
    print("complete", len(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "edits", "simulation", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
