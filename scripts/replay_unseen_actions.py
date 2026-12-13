"""Privileged structural intervention on unseen designs, keeping independent rematching."""

import argparse
import json
from pathlib import Path

import torch
from anonymous_pattern import supervision
from audit_direct_feasibility import solve as feasible
from audit_gather_conflicts import merge
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_prefix_beam import render_choice, sources
from grade_port_stream import RULES, evaluate
from predict_pair_readout import heads
from predict_receiver import load, solve
from predict_stitch_program import digest, record_json
from replay_part_plain import recompute, validate
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of


def fields(r):
    d = r["scores"]["independent"]
    return {
        "valid": r["raw"]["valid"],
        "complete": r["raw"]["complete"],
        "reference": r["reference"],
        "t2": d["t2"],
        "verified": d["verified"],
        "declared": r["scores"]["declared"]["verified"],
        "iou_ppm": d["iou_ppm"],
        "f1_ppm": d["f1_ppm"],
    }


def table(rows):
    out = []
    for tag, group in (
        ("unseen", rows),
        ("new_order", [r for r in rows if r["novel"]]),
    ):
        for key, h in (
            ("all", group),
            ("other", [r for r in group if r["population"] == "other"]),
        ):
            if not h:
                continue
            for m in ("selected", "given"):
                totals = {k: sum(r[m][k] for r in h) for k in h[0][m]}
                for k in ("iou_ppm", "f1_ppm"):
                    totals[k] = round(totals[k] / len(h))
                out.append(
                    {
                        "support": tag,
                        "n": len(group),
                        "subset": key,
                        "cases": len(h),
                        "method": m,
                        **totals,
                    }
                )
    return out


def addresses(obj, entry):
    if entry["drawing"]["status"] != "ok":
        return {"address": 0, "joint": 0, "clean": 0}
    g, _, _, _, _, order, codes = supervision(obj)
    raw = entry["drawing"]["geometry"]
    if structure(raw) != structure(g):
        raise ValueError("Structural replay changed")
    p = parse_output(compact(raw), "geometry")[0]
    truth = expand(g, [codes[j] for j in order])
    pred = expand(raw, entry["rules"]["independent"])
    a, _ = feasible(p, truth)
    b = feasible(p, merge(truth, pred))[0]["feasible"] if a["feasible"] else 0
    return {"address": a["feasible"], "joint": b, "clean": a["cut"]}


def given(ref, entry, population):
    d = entry["drawing"]
    sol = solve(d, {"independent": entry["rules"].get("independent", [])})[
        "independent"
    ]
    stats, proof = evaluate(
        ref,
        contour_key(*structure(json.loads(ref["geometry_text"]))),
        reference(ref),
        {"drawing": d, "solutions": dict.fromkeys(RULES, sol)},
        1,
    )
    entry["solutions"] = {"independent": sol}
    pack = {
        "scores": {"sum": {"raw": stats["raw"], "independent": stats["measured"]}},
        "proof": {
            "sum": {"initial": proof["initial"], "independent": proof["measured"]}
        },
        "exact": {"sum": 1},
    }
    ans = recompute(ref, entry, pack)
    validate(ans, pack, {"family": population})
    return ans, pack


def compare(rows):
    result = []
    for tag, h in (
        ("all", rows),
        ("other", [r for r in rows if r["population"] == "other"]),
    ):
        if not h:
            continue
        extra = {
            k: sum(r["direct"][k] for r in h) for k in ("address", "joint", "clean")
        }
        for k in ("complete", "reference", "t2", "verified", "declared"):
            delta = [r["given"][k] - r["selected"][k] for r in h]
            result.append(
                {
                    "support": "unseen",
                    "n": len(rows),
                    "subset": tag,
                    "cases": len(h),
                    "metric": k,
                    "gain": delta.count(1),
                    "loss": delta.count(-1),
                    "tie": delta.count(0),
                    **extra,
                }
            )
    return result


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    paired,
    refs,
    probe,
    draw,
    replay,
    beam,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    layers, _ = load(fit, cfg, plain, relations, False)
    classifier = heads(relations, plain, cfg)
    pm, pf = inputs(probe, "all", "probe_panel_order")
    dm, _ = inputs(draw, "all", "verify_part_aux")
    rm, rf = inputs(replay, "all", "replay_part_plain")
    bm, bf = inputs(beam, "all", "audit_plain_beam")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not cfg["paired"] == dm["paired"] == digest(paired / "paired.json")
        or dm["fit"] != digest(fit / "done.json")
        or not pm["refs"] == rm["refs"] == bm["refs"] == digest(refs)
        or bm["archives"][2:] != [digest(z / "all/done.json") for z in (draw, replay)]
    ):
        raise ValueError("Changed inputs")
    out.mkdir(exist_ok=True, parents=True)
    src = paired / "program.val.jsonl"
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **bm["helpers"],
                **sources(),
                **signature(
                    (
                        "audit_plain_beam",
                        "anonymous_pattern",
                        "audit_gather_conflicts",
                        "audit_stitch_novelty",
                        "minimum_seam_radius",
                        "free_boundary_lengths",
                    )
                ),
            },
            "program": digest(src),
            "refs": digest(refs),
            "inputs": [digest(t / "all/done.json") for t in (probe, beam, replay)],
            "privileged": "true anonymous structural tokens",
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, (ref, item) in enumerate(
        zip(cohort(paired, refs), records(src), strict=True), 1
    ):
        b = checked(beam, bf, i)
        if not b["unseen"]:
            continue
        f = out / f"case_{i:03d}.json"
        tokens = checked(probe, pf, i)["actions"]["all"]
        old = checked(replay, rf, i)
        obj = json.loads(target_of(item))
        if (
            item["split"] != "val"
            or b["replay"] != rf[f.name]
            or not old["unseen"]
            or tokens
            != supervision({**obj, "relations": [0] * len(obj["stitches"])})[1]
        ):
            raise ValueError("Changed structural input")
        entry = render_choice(
            net, x[i - 1 : i], classifier, layers["independent"], tokens, i, 1.1
        )
        result, detail = given(ref, entry, b["population"])
        row = {
            "rank": i,
            "source": stamp,
            "input": bf[f.name],
            "history": pf[f.name],
            "novel": b["novel"],
            "population": b["population"],
            "selected": fields(old),
            "given": fields(result),
            "direct": addresses(obj, entry),
        }
        record_json(
            f,
            json.loads(
                compact({**row, "entry": entry, "trace": detail, "replay": result})
            ),
        )
        files[f.name] = digest(f)
        rows.append(row)
        if first and len(rows) == 8:
            break
        if len(rows) % 20 == 0:
            print(len(rows), flush=True)
    if len(rows) != (8 if first else 111):
        raise ValueError("Wrong population")
    finish(
        out,
        "first" if first else "all",
        files,
        {"summary.csv": table(rows), "pairs.csv": compare(rows)},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "paired",
        "refs",
        "probe",
        "draw",
        "replay",
        "beam",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
