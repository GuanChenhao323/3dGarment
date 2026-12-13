"""Post-selection replay of nonmodal verifications from new family-loss paths."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from draw_live_address import selected
from draw_port_stream import checked
from draw_spatial_ratio import context, realize
from grade_port_stream import RULES, evaluate
from grade_spatial_ratio import requests
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from train_pair_readout import backbone


@torch.no_grad()
def run(features, data, serial, plain, relations, paired, refs, fit, draw, grade, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    models = heads(relations, plain, cfg)
    fm, ff = inputs(fit, "all", "train_action_family")
    dm, df = inputs(draw, "all", "draw_action_family")
    gm, gf = inputs(grade, "all", "grade_action_family")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or fm["paired"] != cfg["paired"]
        or cfg["paired"] != digest(paired / "paired.json")
        or gm["refs"] != digest(refs)
        or dm["family"] != digest(fit / "all/done.json")
        or gm["draw"] != digest(draw / "protocol.json")
    ):
        raise ValueError("Different result")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **gm["helpers"],
                **signature(
                    ("draw_spatial_ratio", "grade_spatial_ratio", "grade_action_family")
                ),
            },
            "archives": [digest(z / "all/done.json") for z in (fit, draw, grade)],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    eligible = wins = total = 0
    for i, ref in enumerate(cohort(paired, refs), 1):
        total += 1
        f = out / f"case_{i:03d}.json"
        old = checked(grade, gf, i)
        if old["population"] != "other":
            continue
        eligible += 1
        if not old["scores"]["family_late"]["verified"]:
            continue
        wins += 1
        if old["reuse"] != "family":
            continue
        seq = selected(checked(fit, ff, i))
        row = checked(draw, df, i)
        if row["family"] != ff[f.name] or old["input"] != df[f.name]:
            raise ValueError("Changed inputs")
        z = row["entries"]["family"]
        _, state = context(net, x[i - 1 : i], seq, models)
        codes = z["rules"]
        plans = {
            "predicted": codes,
            "modal": [[t[0], t[1], 1.1] if t else 0 for t in codes],
            "equal": [0] * len(codes),
        }
        drawings = realize(seq, state, z["free"], plans)
        if drawings["predicted"] != z["late"]["drawing"]:
            raise ValueError("Changed Late input")
        ops = old["proof"]["family"]["late"]["initial"]["ops"]
        req = requests(
            drawings["predicted"]["geometry"],
            {"late": codes, "modal": plans["modal"]},
            ops,
            z["free"]["before"],
        )
        goal = contour_key(*structure(json.loads(ref["geometry_text"])))
        gt = reference(ref)
        proof = {}
        for m, d in drawings.items():
            result = solve(d, {"independent": plans[m]})["independent"]
            scores, trace = evaluate(
                ref,
                goal,
                gt,
                {"drawing": d, "solutions": dict.fromkeys(RULES, result)},
                old["exact"]["family"],
            )
            stats = scores["measured"]
            if m == "predicted" and (
                result != row["steps"]["family"]["late"]["independent"]
                or any(old["scores"]["family_late"][k] != v for k, v in stats.items())
            ):
                raise ValueError("Changed score")
            same = (
                trace["initial"]["correspondence"]
                == old["proof"]["family"]["late"]["initial"]["correspondence"]
            )
            proof[m] = {
                "solution": result,
                "score": stats,
                "initial": trace["initial"],
                "final": trace["measured"],
                "same": same,
            }
            print(
                m,
                "same",
                same,
                {
                    k: stats[k]
                    for k in (
                        "matched",
                        "over",
                        "verified",
                        "t2",
                        "t1_fail",
                        "iou_ppm",
                        "f1_ppm",
                    )
                },
            )
        print(
            "reference gathers, correct donor, predicted and modal hits",
            len(req),
            sum(v["role"] for v in req),
            *[sum(v[k]["hit"] for v in req if v["role"]) for k in ("late", "modal")],
        )
        record_json(
            f,
            {
                "rank": i,
                "source": stamp,
                "input": gf[f.name],
                "requests": req,
                "plans": plans,
                "drawings": drawings,
                "proof": proof,
            },
        )
        files[f.name] = digest(f)
    if total != 500:
        raise ValueError("Missing cases")
    record_json(
        out / "done.json",
        {
            "source": stamp,
            "total": total,
            "eligible": eligible,
            "wins": wins,
            "files": files,
        },
    )
    print("nonmodal, verified, newly decoded", eligible, wins, len(files))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "paired",
        "refs",
        "fit",
        "draw",
        "grade",
        "out",
    ):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
