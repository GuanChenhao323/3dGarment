"""Rejoin independently rematched pooled outputs with their verified common inputs."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, METRICS
from predict_stitch_program import digest, record_json
from project_run_pool import ARMS
from score_joint_runs import effect
from score_live_address import cohorts
from seam_fragments import signature
from summarize_visual_mates import interval


def merge(controls, local, modified):
    out = {}
    if any(controls[k] != local[k] for k in ("unseen", "novel", "population")):
        raise ValueError("Wrong strata")
    for m in ARMS:
        prior = local["scores"][m]
        original = {k: prior[k] for k in FIELDS}
        pooled = modified["scores"].get(m, original)
        changed = controls["scores"][m]["changed"]
        if changed != int(m in modified["scores"]):
            raise ValueError("Missing redrawn sample")
        for name, val in ((m, original), (m + "_pool", pooled)):
            c = controls["scores"][name]
            if (
                any(val[k] != c[k] for k in ("directed", "over"))
                or val["generation_rejected"] != c["rejected"]
                or any(val[k] != prior[k] for k in ("matched", "complete"))
            ):
                raise ValueError("Changed fixed comparison")
            out[name] = val
    return out


def report(rows, first):
    table = []
    tests = []
    for tag, g in [("pilot", rows)] if first else cohorts(rows):
        for m in ARMS:
            comp = m + "_pool"
            for name in (m, comp):
                z = aggregate([r["scores"][name] for r in g], FIELDS)
                table.append({"support": tag, "method": name, "n": len(g), **z})
            if first:
                continue
            keys = METRICS + ("over", "directed")
            delta = np.array(
                [
                    [
                        (r["scores"][m][k] - r["scores"][comp][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in keys
                    ]
                    for r in g
                ]
            )
            for k, col, ci in zip(keys, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, m, comp, k, col, ci))
    return {"whole.csv": table, **({"pairs.csv": tests} if tests else {})}


def run(control, grade, rematch, out, first):
    roots = [control, grade, rematch]
    names = ("grade_run_pool", "grade_common_start", "rematch_run_pool")
    meta, h = zip(
        *(inputs(p, "all", n) for p, n in zip(roots, names, strict=True)), strict=True
    )
    links = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[2]["inputs"][:3]
        != [meta[0]["inputs"][0], meta[0]["inputs"][-1], links[0]]
        or meta[1]["refs"] != meta[2]["refs"]
    ):
        raise ValueError("Different projections")
    for p, n, hashes in zip(roots, names, h, strict=True):
        _, pilot = inputs(p, "first", n)
        checks = {k: v for k, v in pilot.items() if k.startswith("case_")}
        if len(checks) != 8 or any(hashes[k] != v for k, v in checks.items()):
            raise ValueError("Changed pilot")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *names,
                    "score_joint_runs",
                    "score_live_address",
                    "summarize_visual_mates",
                    "grade_direct_control",
                    "grade_port_stream",
                    "project_run_pool",
                )
            ),
            "inputs": links,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        c, b, d = [checked(p, hh, i) for p, hh in zip(roots, h, strict=True)]
        hashes = [hh[f] for hh in h]
        if c["input"][:3] != [b["input"][j] for j in (0, 3, 2)] or d["input"] != [
            b["input"][0],
            c["input"][-1],
            hashes[0],
            b["input"][4],
        ]:
            raise ValueError("Wrong case")
        row = {
            "source": stamp,
            "rank": i,
            "input": hashes,
            "scores": merge(c, b, d),
            **{k: b[k] for k in ("population", "novel", "unseen")},
        }
        record_json(out / f, row)
        rows.append(row)
        files[f] = digest(out / f)
    finish(out, "first" if first else "all", files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("control", "grade", "rematch", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
