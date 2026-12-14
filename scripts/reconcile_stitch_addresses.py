"""Regrade changed calibration drawings after canonicalizing only the equality baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_addresses import assess, tables
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from score_coupled_images import cohort
from score_stitch_program import reference

from sewable.gen.stitch_program import compact

LEGACY = "2d37a25e171a4a8ff026edcb509ea74921e78aef8578bac1d07278093786762a"


def resolved(block, k):
    obj = block[k]
    return block[obj["owner"]] if "owner" in obj else obj


def compare(old, new):
    if old["coverage"] != new["coverage"]:
        raise ValueError("Different address coverage")
    a, b = old["variants"], new["variants"]
    for k in ("emitted", "procedure", "length"):
        if resolved(a, k) != resolved(b, k):
            raise ValueError("Changed control")
    x, y = a["equal"], b["equal"]
    if x["status"] != y["status"] or y["status"] != "ok":
        raise ValueError("Invalid equality replay")
    want = [["seam_equal", *pair(*op[1:])] for op in x["operations"]]
    if compact(want) != compact(y["operations"]):
        raise ValueError("Changed operation")
    if x["vertices"].keys() != y["vertices"].keys():
        raise ValueError("Roster changed")
    return max(
        float(np.abs(np.asarray(v) - y["vertices"][k]).max())
        for k, v in x["vertices"].items()
    )


def run(data, refs, previous, grades, draw, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Private study")
    dm, df = inputs(draw, "all", "project_stitch_addresses")
    gm, pilot = inputs(out, "first", "grade_stitch_addresses")
    if (
        not dm["calibration"]
        or dm["paired"] != digest(data / "paired.json")
        or gm["refs"] != digest(refs)
        or gm["draw"] != digest(draw / "protocol.json")
    ):
        raise ValueError("Different calibration")
    if read(previous / "protocol.json") != {**dm, "code": LEGACY} or read(
        grades / "protocol.json"
    ) != {
        **gm,
        "draw": digest(previous / "protocol.json"),
        "helpers": {**gm["helpers"], "project_stitch_addresses": LEGACY},
    }:
        raise ValueError("Changes beyond canonical order")
    pf = sealed(previous, "all")
    gf = sealed(grades, "all")
    stamp = digest(out / "protocol.json")
    cases, texts, source = answers(data, None, False)
    if dm["inputs"] != source:
        raise ValueError("Changed source")
    truth = cohort(data, refs)
    changes = []
    files = {}
    rows = []
    for i, (case, ref, text) in enumerate(
        zip(cases, truth, texts["program"], strict=True), 1
    ):
        name = f"case_{i:03d}.json"
        p = checked(previous, pf, i)
        g = checked(grades, gf, i)
        d = checked(draw, df, i)
        if not (
            p["design"] == d["design"] == ref["design_id"] == case["design_id"]
            and g["input"] == pf[name]
        ):
            raise ValueError("Mismatched rank")
        diff = compare(p["drawings"]["program"], d["drawings"]["program"])
        # A changed alias changes the stored proof even for identical coordinates.
        moved_alias = any(
            p["drawings"]["program"]["variants"][k].get("owner") != v.get("owner")
            for k, v in d["drawings"]["program"]["variants"].items()
        )
        item = {**g, "source": stamp, "input": df[name]}
        if diff or moved_alias or i <= 8:
            vals, proof = assess(
                text, "program", d["drawings"]["program"], reference(ref)
            )
            results = {"program_" + k: v for k, v in vals.items()}
            for k, v in results.items():
                if (k != "program_equal" or not diff) and g["results"][k] != v:
                    raise ValueError("Changed unaffected score")
            item.update(results=results, proof={"program": proof})
            item = json.loads(compact(item))
            changes.append(
                {
                    "rank": i,
                    "difference": diff,
                    "alias": moved_alias,
                    "fields": [
                        k
                        for k, v in results["program_equal"].items()
                        if g["results"]["program_equal"][k] != v
                    ],
                }
            )
        if i <= 8 and checked(out, pilot, i) != item:
            raise ValueError("Pilot drift")
        record_json(out / name, item)
        files[name] = digest(out / name)
        rows.append(item["results"])
    name = "reconciliation.json"
    record_json(
        out / name,
        {
            "code": digest(Path(__file__)),
            "source": stamp,
            "changes": changes,
            "archives": [digest(x / "all/done.json") for x in (previous, grades, draw)],
        },
    )
    files[name] = digest(out / name)
    print(
        "remeasured",
        len(changes),
        "changed coordinates",
        sum(r["difference"] > 0 for r in changes),
        "above 1e-8",
        sum(r["difference"] > 1e-8 for r in changes),
        flush=True,
    )
    finish(out, "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "refs", "previous", "grades", "draw", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
