"""Replay selected owners and inspect tail distances without removing invalid patterns."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_action_family import owner
from draw_live_address import selected
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_live_address import POLICIES
from guard_cut_geometry import failures
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.eval.metrics import panel_outline, polygon_centroid
from sewable.gen.stitch_program import compact


def outlier(entry, mode, policy):
    shape = policy.split("_")[0]
    rule = "equal" if policy.endswith("_eq") else "independent"
    d = entry["entries"][mode][shape]["drawing"]
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    q = restore(p, **entry["steps"][mode][shape][rule]["step"])
    details = []
    for pan in q.panels.values():
        v = panel_outline(pan)
        x, y = v.T
        area = abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))) / 2
        checks = {key[1] for key in failures(q, {pan.name})}
        details.append(
            {
                "centroid_um": round(1000 * np.abs(polygon_centroid(v)).max()),
                "extent_um": round(1000 * np.abs(v).max()),
                "area_ppm": round(1e6 * area / max(1.0, np.prod(np.ptp(v, axis=0)))),
                **{
                    k: int(k in checks)
                    for k in ("tiny_panel", "self_intersection", "spike")
                },
            }
        )
    return max(details, key=lambda a: a["centroid_um"])


def report(rows):
    table = []
    for tag in ("all", "ordinary", "modal", "other"):
        g = [r for r in rows if tag == "all" or r["population"] == tag]
        if not g:
            continue
        for m in ("plain", "rounds", "recent", "family"):
            for p in POLICIES:
                v = [x["scores"][m + "_" + p] for x in g]
                ctrl = [x["scores"][m + "_free_eq"] for x in g]
                delta = [
                    a["verified"] - b["verified"] for a, b in zip(v, ctrl, strict=True)
                ]
                d = [r["cd_um"] for r in v if r["valid"]]
                table.append(
                    {
                        "n": len(rows),
                        "subset": tag,
                        "cases": len(g),
                        "method": m,
                        "policy": p,
                        "valid": len(d),
                        "median_um": round(float(np.median(d))) if d else 0,
                        "mean_um": round(sum(d) / len(d)) if d else 0,
                        "max_um": max(d, default=0),
                        "above_meter": sum(y > 1000000 for y in d),
                        "gains": delta.count(1),
                        "losses": delta.count(-1),
                        **{
                            k: sum(r[k] for r in v)
                            for k in (
                                "verified",
                                "exact_verified",
                                "t2",
                                "complete",
                                "t1_fail",
                            )
                        },
                    }
                )
    return {"audit.csv": table}


def run(pred, draw, grade, family, render, score, out, first):
    archives = (pred, draw, grade, family, render, score)
    names = (
        "predict_live_address",
        "draw_live_address",
        "grade_live_address",
        "train_action_family",
        "draw_action_family",
        "grade_action_family",
    )
    info = [inputs(z, "all", k) for z, k in zip(archives, names, strict=True)]
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **info[2][0]["helpers"],
                **info[5][0]["helpers"],
                **signature(names),
            },
            "runs": [digest(z / "all/done.json") for z in archives],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        x, d, g, y, r, s = [
            checked(z, v[1], i) for z, v in zip(archives, info, strict=True)
        ]
        hashes = [v[1][f.name] for v in info]
        key = owner(selected(y), x)
        if (
            d["input"] != hashes[0]
            or g["input"] != hashes[1]
            or s["base"] != hashes[2]
            or r["family"] != hashes[3]
            or r["input"] != hashes[0]
            or s["input"] != hashes[4]
            or r["use"] != key
            or s["reuse"] != key
            or s["population"] != g["population"]
        ):
            raise ValueError("Unpaired inputs")
        values = dict(g["scores"])
        for p in POLICIES:
            v = s["scores"]["family_" + p]
            if s["scores"]["plain_" + p] != values["plain_" + p] or (
                key != "family" and v != values[key + "_" + p]
            ):
                raise ValueError("Reuse")
            values["family_" + p] = v
        tail = {}
        for name, a in values.items():
            if a["cd_um"] <= 1000000:
                continue
            mode, p = name.split("_", 1)
            k = key if mode == "family" else mode
            src = r if k == "family" else d
            k = k if src is r else d["use"][k]
            if k != "plain":
                tail[name] = outlier(src, k, p)
        row = {
            "source": stamp,
            "rank": i,
            "inputs": hashes,
            "owner": key,
            "population": g["population"],
            "tail": tail,
            "scores": {
                m: {
                    k: v[k]
                    for k in (
                        "valid",
                        "verified",
                        "exact_verified",
                        "t2",
                        "complete",
                        "t1_fail",
                        "cd_um",
                    )
                }
                for m, v in values.items()
            },
        }
        record_json(f, row)
        files[f.name] = digest(f)
        rows.append(row)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "draw", "grade", "family", "render", "score", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
