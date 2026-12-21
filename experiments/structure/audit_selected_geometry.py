"""Diagnose the newly reachable cyclic program without changing its official score."""

import argparse
from pathlib import Path

import torch
from check_plan_evidence import render
from draw_port_stream import checked
from minimum_seam_radius import isolated
from plan_conditional_links import private
from predict_stitch_program import read
from score_coupled_images import cohort
from score_stitch_program import parse_output

from experiments.structure import contact_obstructions, placement_costs
from experiments.structure import grade_selected_graph as study
from sewable.gen.stitch_program import compact, expand

RECEIPT = "bbabbe15da584d0a96921a8f22206b848831c4ffb288168c1bb620e857f4cf0d"


def analyze(head, record, ref):
    entry = record["entry"]
    z = record["scores"]
    raw = z["raw"]
    final = z["program"]
    row = {
        "head": head,
        "valid": raw["valid"],
        "matched": raw["matched"],
        "complete": raw["complete"],
        "full_rule": final["full_rule"],
        "t2": final["t2"],
        "self_pass": final["self_pass"],
        "cut": final["t1_fail"],
        "verified": final["verified"],
        "joint": final["joint"],
        "iou_ppm": final["iou_ppm"],
        "f1_ppm": final["f1_ppm"],
    }
    if not raw["valid"]:
        raise ValueError("No valid geometry to diagnose")
    g = entry["drawing"]["geometry"]
    p = parse_output(compact(g), "geometry")[0]
    stats = placement_costs.measure(entry, ref)
    if stats["complete"] != raw["complete"] or stats["initial"] != final["full_rule"]:
        raise ValueError("Changed geometric check")
    ops = expand(g, entry["rules"]["program"])
    moving, fixed = isolated(p, ops, 10.0)
    if final["self_pass"] and moving:
        raise ValueError("Unreachable solved operation")
    row.update(
        stitches=len(ops),
        reassigned_panels=stats["changed"],
        same=int(stats["same"]),
        replay=stats["replay"],
        isolated=len(moving),
        fixed=len(fixed),
    )
    if not raw["complete"] and final["valid"]:
        diagnosis = contact_obstructions.assess(entry, ref, z)
        row.update(level=diagnosis["level"], broken=len(diagnosis["broken"]))
    else:
        row.update(level=-1, broken=-1)
    return row


def run(features, root, paired, refs, published):
    private(root)
    torch.set_num_threads(1)
    source = study.verify(root / study.STUDY, RECEIPT)
    if read(source[0] / "protocol.json") != study.protocol(features, paired, refs):
        raise ValueError("Protocol mismatch")
    cases = [checked(*source, i) for i in range(1, 501)]
    for name, table in study.tables(cases).items():
        if render(table) != (source[0] / "all" / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Table drift")
    truth = cohort(paired, refs)
    target = [(v, k) for v in cases if v["novel"] for k in study.choice(v, "complete")]
    if len(target) != 1:
        raise ValueError("Changed diagnostic stratum")
    v, k = target[0]
    results = [
        analyze(h, v["geometry"][k][h], truth[v["rank"] - 1]) for h in study.HEADS
    ]
    blob = render(results)
    if published and blob != Path("reports/selected_diagnosis.csv").read_bytes():
        raise ValueError("Diagnostic drift")
    print(blob.decode("ascii"), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
