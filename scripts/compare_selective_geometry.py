"""Paired external controls for the selective policies on the same development images."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_selective_gathers import CHOICES, GRADE, LOOKUP, METHODS
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from summarize_visual_mates import interval

SELECTED = "95e7bd9034e2c582031e3c9c52a8bf6f6f2587c1d296787d8323be561dd651cb"
CONTROLS = ("geometry_equal", "geometry_procedure")
FIELDS = ("verified", "t2", "iou_ppm", "f1_ppm")


def paired(rows):
    if len(rows) != 500:
        raise ValueError("Changed denominator")
    table = []
    for m in METHODS:
        for control in CONTROLS:
            diff = np.array(
                [
                    [
                        (r[m][k] - r[control][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in FIELDS
                    ]
                    for r in rows
                ]
            )
            for k, col, (mean, lo, hi) in zip(
                FIELDS, diff.T, interval(diff), strict=True
            ):
                table.append(
                    {
                        "method": m,
                        "control": control,
                        "metric": k,
                        "gain": int((col > 0).sum()),
                        "loss": int((col < 0).sum()),
                        "mean_ppm": int(mean),
                        "lo_ppm": int(lo),
                        "hi_ppm": int(hi),
                    }
                )
    return table


def run(root, lookup, first, published):
    private(root)
    pred = root / "selective_grade"
    out = root / "selective_geometry"
    a, idx = inputs(pred, "all", "grade_selective_gathers")
    b, ff = inputs(lookup, "all", "grade_stitch_addresses")
    if (
        a["seals"] != [CHOICES, GRADE, LOOKUP]
        or digest(pred / "all/done.json") != SELECTED
        or digest(lookup / "all/done.json") != LOOKUP
    ):
        raise ValueError("Unpaired archives")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature(("grade_selective_gathers",)),
        },
        "selected": SELECTED,
        "lookup": LOOKUP,
    }
    if not first:
        old, of = inputs(out, "all" if published else "first", Path(__file__).stem)
        if old != meta:
            raise ValueError("Protocol drift")
    records = {}
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        choice = checked(pred, idx, i)
        ref = checked(lookup, ff, i)
        if choice["input"][2] != ff[name] or any(
            choice["scores"]["emitted"][k] != ref["results"]["program_emitted"][k]
            for k in FIELDS
        ):
            raise ValueError("Unpaired image")
        values = {m: {k: v[k] for k in FIELDS} for m, v in choice["scores"].items()}
        for m in CONTROLS:
            values[m] = {k: ref["results"][m][k] for k in FIELDS}
        rows.append(values)
        r = {"rank": i, "input": [idx[name], ff[name]], "values": values}
        if (
            not first
            and (published or i <= 8)
            and checked(out, of, i) != {**r, "source": digest(out / "protocol.json")}
        ):
            raise ValueError("Grade drift")
        records[name] = r
    name = "selective_geometry.csv"
    tables = {} if first else {name: paired(rows)}
    if published:
        if (
            not render(tables[name])
            == (out / "all" / name).read_bytes()
            == (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Published effects changed")
        print("Verified cross-generator pairs")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    sig = digest(out / "protocol.json")
    files = {}
    for key, r in records.items():
        record_json(out / key, {**r, "source": sig})
        files[key] = digest(out / key)
    finish(out, "first" if first else "all", files, tables)
    if not first:
        print(name, digest(out / "all" / name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "lookup"):
        parser.add_argument(k, type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
