"""Paired mesh comparisons and the nine previously traced edit variants."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_seam_sampling import audit
from predict_stitch_program import digest, read, record_json
from score_live_address import cohorts
from seam_fragments import signature
from summarize_visual_mates import interval
from trace_gain_assembly import ARMS, prepare

METRICS = (
    "new",
    "fixed",
    "bad",
    "own_new",
    "design_new",
    "retained",
    "added",
    "issues",
    "failed",
    "skinny",
    "angle_mdeg",
    "vertices",
    "triangles",
)


def compare(rows):
    table = []
    for tag, group in cohorts(rows):
        if tag not in ("total", "unseen", "other"):
            continue
        for m in ("standard", "curvature"):
            delta = np.array(
                [
                    [r["scores"]["program"][k] - r["scores"][m][k] for k in METRICS]
                    for r in group
                ]
            )
            for k, v, (mean, lo, hi) in zip(
                METRICS, delta.T, interval(delta), strict=True
            ):
                table.append(
                    {
                        "support": tag,
                        "method": "program",
                        "control": m,
                        "n": len(group),
                        "metric": k,
                        "lower": int(sum(v < 0)),
                        "higher": int(sum(v > 0)),
                        "sum": int(v.sum()),
                        "mean_millionths": int(mean),
                        "lo_millionths": int(lo),
                        "hi_millionths": int(hi),
                    }
                )
    return table


def run(vec, common, base, grade, assembly, sampling, out, first):
    roots = (vec, common, base, grade, assembly, sampling)
    names = (
        "draw_panel_vectors",
        "project_common_start",
        "grade_panel_vectors",
        "grade_action_lookup",
        "trace_gain_assembly",
        "grade_seam_sampling",
    )
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[4]["inputs"] != hashes[:4]
        or meta[5]["inputs"][:3] != [hashes[j] for j in (0, 2, 1)]
        or any(
            digest(Path("sewable") / (k + ".py")) != v
            for m in meta[-2:]
            for k, v in m["modules"].items()
        )
    ):
        raise ValueError("Changed experiment")
    _, pilot = inputs(sampling, "first", names[-1])
    if any(locks[-1][k] != v for k, v in pilot.items() if k.startswith("case_")):
        raise ValueError("Different pilot")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**meta[4]["helpers"], **meta[5]["helpers"], **signature(names)},
            "inputs": hashes,
        },
    )
    table = []
    for j, i in enumerate(meta[4]["indices"]):
        if first and j:
            break
        layout = f"layout_{j + 1}"
        cases, _ = prepare(
            *(checked(p, h, i) for p, h in zip(roots[:4], locks[:4], strict=True))
        )
        for condition in ARMS:
            path = f"{layout}/{condition}/audit.json"
            if digest(assembly / path) != locks[4][path]:
                raise ValueError("Changed mesh archive")
            old = read(assembly / path)["fields"]
            q, ops, truth = cases[condition]
            scores, _ = audit(q, ops, truth, False, True)
            if scores["standard"]["bad"] != old["mesh_bad"]:
                raise ValueError("Could not replay")
            if condition == "separate" and any(
                z["bad"] != checked(sampling, locks[-1], i)["scores"][m]["bad"]
                for m, z in scores.items()
            ):
                raise ValueError("Different source scores")
            for m, z in scores.items():
                table.append(
                    {
                        "subset": layout,
                        "policy": condition,
                        "method": m,
                        **{
                            k: z[k]
                            for k in (
                                "prev",
                                "bad",
                                "new",
                                "fixed",
                                "added",
                                "issues",
                                "failed",
                                "skinny",
                                "angle_mdeg",
                            )
                        },
                    }
                )
    summary = {"edits.csv": table}
    if not first:
        rows = [checked(sampling, locks[-1], i) for i in range(1, 501)]
        summary["pairs.csv"] = compare(rows)
    finish(out, "first" if first else "all", {}, summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("vec", "common", "base", "grade", "assembly", "sampling", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
