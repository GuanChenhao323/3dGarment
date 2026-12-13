"""Audit unique original drawings, request weights and contact before gravity."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from probe_drape_support import load
from seam_fragments import signature


def report(seq):
    table = []
    groups = (
        ("all", seq),
        ("low", [s for s in seq if s["low"]]),
        ("high", [s for s in seq if not s["low"]]),
    )
    for name, group in groups:
        if not group:
            continue
        for state in ("start", "closed", "final"):
            s = [r[state] for r in group]
            table.append(
                {
                    "support": name,
                    "state": state,
                    "n": len(s),
                    "requests": sum(r["n"] for r in group),
                    "below": sum(r["below"] for r in s),
                    "inside": sum(r["inside"] for r in s),
                    "crossing": sum(r["crossing"] for r in s),
                    "near_body": sum(r["near"] for r in s),
                    "weighted_below": sum(r[state]["below"] * r["n"] for r in group),
                    "all_below": sum(r[state]["edits_below"] == r["n"] for r in group),
                    "any_below": sum(r[state]["edits_below"] > 0 for r in group),
                    "edits_below": sum(r["edits_below"] for r in s),
                    "median_top_um": round(
                        1000 * float(np.median([r["top"] for r in s]))
                    ),
                    "median_min_sdf_um": round(
                        1000 * float(np.median([r["sdf"] for r in s]))
                    ),
                }
            )
    return {"composition.csv": table}


def run(root, grade, out, first):
    m, h = inputs(root, "all", "drape_alterations")
    g, s = inputs(grade, "all", "score_drape_alterations")
    path = grade / "all_rows.json"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or g["source"] != digest(root / "protocol.json")
        or digest(path) != s[path.name]
        or read(path)["input"] != digest(root / "all/done.json")
    ):
        raise ValueError("Different dynamics")
    rows = read(path)["rows"]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **m["helpers"],
                **signature(
                    (
                        "probe_drape_support",
                        "drape_alterations",
                        "score_drape_alterations",
                    )
                ),
            },
            "inputs": [digest(p / "all/done.json") for p in (root, grade)],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "audit_drape_parents")[1]
    files = {}
    data = []
    for i in sorted({r["rank"] for r in rows}):
        f = f"case_{i:03d}.json"
        z = checked(root, h, i)
        base = load(root, h, z["base"])["states"]
        group = [r for r in rows if r["rank"] == i]
        if len(z["events"]) != len(group):
            raise ValueError("Lost edit")
        result = {
            "source": stamp,
            "rank": i,
            "input": h[f],
            "low": base["closed"]["top"] < 1200,
            "n": len(group),
        }
        for k, v in base.items():
            stats = {
                "below": int(v["top"] < 0),
                "inside": int(v["inside"] > 0),
                "crossing": int(v["nonlocal_pairs"] > 0),
                "near": int(v["min_distance"] <= 3),
                "sdf": v["min_distance"],
                "top": v["top"],
                "edits_below": sum(r[k][1]["below"] for r in group),
            }
            if any(
                r[k][0][key] != stats[key]
                for key in ("below", "inside", "crossing")
                for r in group
            ):
                raise ValueError("Changed baseline")
            result[k] = stats
        record_json(out / f, result)
        files[f] = digest(out / f)
        if f in pilot and files[f] != pilot[f]:
            raise ValueError("Changed pilot")
        data.append(result)
        if first and len(data) == 2:
            break
    if not first and (len(data), len(rows)) != (53, 135):
        raise ValueError("Different cohort")
    finish(out, "first" if first else "all", files, report(data))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
