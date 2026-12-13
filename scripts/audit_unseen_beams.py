"""Privileged coverage audit of frozen candidates on unseen nonmodal designs."""

import argparse
import json
from pathlib import Path

import torch
from anonymous_pattern import plan
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_completed_pairs import ARMS
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from grade_port_stream import evaluate
from metric_policy_factorial import restrict
from predict_completed_pairs import read_pair, restore
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from run_free_boundary import attempt
from score_coupled_images import cohort
from score_stitch_program import reference
from score_stitch_vertex import grade
from seam_fragments import signature
from stitch_topology import contour_key, structure
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact

CHECKS = ("pred", "full", "oracle")
FIELDS = (
    "count",
    "drawn",
    "exact",
    "complete",
    "exact_complete",
    "pred",
    "full",
    "oracle",
)


def assess(draft, ref, truth, target, codes):
    d = {"status": "limit"} if draft["status"] == "overflow" else draft
    base, tr, p = grade(d, *truth, None)
    proof = {"base": base, "initial": tr}
    vals = {
        "drawn": base["valid"],
        "complete": base["complete"],
        **dict.fromkeys(CHECKS, 0),
    }
    if base["complete"]:
        ops = tr["ops"]
        if not len(p.stitches) == len(codes) == len(ops):
            raise ValueError("Incomplete")
        diag = attempt(p, ops, True, any(o[0] != "seam_equal" for o in ops))
        solutions = {
            "equal": solve(d, {"program": restrict(codes)})["program"],
            "program": solve(d, {"program": codes})["program"],
            "measured": diag,
        }
        exact = int(contour_key(*structure(d["geometry"])) == target)
        stats, trace = evaluate(
            ref, target, truth, {"drawing": d, "solutions": solutions}, exact
        )
        if compact(tr) != compact(trace["initial"]):
            raise ValueError("Changed matches")
        proof.update(solutions=solutions, scores=stats, trace=trace)
        vals.update(
            {
                k: stats[slot]["verified"]
                for k, slot in zip(CHECKS, solutions, strict=True)
            }
        )
    return vals, proof


def audit(i, ref, b, struct, orig, archive, models):
    net, img, cls, layer, vec, nets = models
    truth = reference(ref)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    required = len(truth[0].stitches)
    drawings = {}
    memo = {}
    details = {}
    result = {}
    for m in ARMS:
        block = b[m]
        pick = block["picks"]["mean"]
        old = orig["entries"][orig["owners"][m]]["free"]
        scores = archive["scores"][m + "_raw"]
        rows = []
        for j, (path, structural) in enumerate(
            zip(block["beam"], struct[m]["individual"], strict=True)
        ):
            tokens = path["actions"]
            count = int(len(plan(tokens)[1]) == required)
            if count != structural["stitches"]:
                raise ValueError("Wrong count filter")
            v = {
                **dict.fromkeys(FIELDS, 0),
                "count": count,
                "exact": structural["exact"],
                "picked": int(j == pick),
            }
            if count:
                key = tuple(tokens)
                if key not in memo:
                    raw = render_choice(net, img, cls, layer, tokens, i, 1.1)
                    ds = proposals(
                        net,
                        img,
                        tokens,
                        vec,
                        cls,
                        raw["drawing"],
                        raw["rules"].get("independent", []),
                    )
                    memo[key] = str(len(memo))
                    drawings[memo[key]] = ds["free"]["drawing"]
                draft = drawings[memo[key]]
                codes = read_pair(
                    *nets["detached" if m == "plain" else "joint"],
                    img,
                    {**block, "picks": {"mean": j}},
                )
                stats, proof = assess(draft, ref, truth, target, codes)
                if stats["drawn"] and v["exact"] != int(
                    contour_key(*structure(draft["geometry"])) == target
                ):
                    raise ValueError("Changed topology")
                v.update(stats, exact_complete=v["exact"] * stats["complete"])
                details[f"{m}_{j}"] = {
                    "draft": memo[key],
                    "codes": codes,
                    "proof": proof,
                }
                if pick == j and (
                    draft != old
                    or codes != b["pair"][m]
                    or any(
                        scores[k] != proof["base"][k]
                        for k in (
                            "valid",
                            "matched",
                            "complete",
                            "over",
                            "iou_ppm",
                            "f1_ppm",
                        )
                    )
                ):
                    raise ValueError("Changed selected case")
            rows.append(v)
        if sum(v["picked"] * v["complete"] for v in rows) != scores["complete"]:
            raise ValueError("Count filter missed a complete match")
        result[m] = rows
    return {"paths": result, "drawings": drawings, "proof": details}


def summarize(rows):
    table = []
    for m in (*ARMS, "union"):
        blocks = [
            [v for a in (ARMS if m == "union" else (m,)) for v in r[a]] for r in rows
        ]
        for policy in ("picked", "any"):
            sel = [[v for v in b if policy == "any" or v["picked"]] for b in blocks]
            table.append(
                {
                    "support": "unseen_other",
                    "method": m,
                    "policy": policy,
                    "n": len(rows),
                    "present": sum(bool(b) for b in sel),
                    "paths": sum(map(len, sel)),
                    **{k: sum(any(v[k] for v in b) for b in sel) for k in FIELDS},
                    **{"paths_" + k: sum(v[k] for b in sel for v in b) for k in FIELDS},
                }
            )
    return table


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    folder,
    prior,
    trained,
    pred,
    paths,
    draw,
    endpoint,
    paired,
    refs,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    layers, small = receivers(fit, cfg, plain, relations, False)
    vec, short = load(folder, cfg, plain, relations, fit)
    cls = heads(relations, plain, cfg)
    nets, info = restore(trained, prior, cfg, x, False)
    sources = [
        (pred, "predict_completed_pairs"),
        (paths, "score_completed_pairs"),
        (draw, "draw_completed_pairs"),
        (endpoint, "check_completed_pairs"),
    ]
    meta, files = zip(*(inputs(z, "all", m) for z, m in sources), strict=True)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or small
        or short
        or info["small"]
        or meta[0]["fit"] != digest(trained / "done.json")
        or meta[2]["fit"] != digest(fit / "done.json")
        or meta[1]["refs"] != digest(refs)
        or meta[3]["paired"] != digest(paired / "paired.json")
        or meta[3]["paths"] != digest(paths / "all/done.json")
        or meta[2]["pred"] != digest(pred / "all/done.json")
    ):
        raise ValueError("Wrong data")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[3]["helpers"],
                **signature(
                    tuple(m for _, m in sources)
                    + (
                        "predict_completed_pairs",
                        "draw_panel_vectors",
                        "draw_prefix_beam",
                        "train_panel_vectors",
                        "grade_port_stream",
                        "score_stitch_vertex",
                    )
                ),
            },
            "inputs": [digest(z / "all/done.json") for z, _ in sources],
            "vector": digest(folder / "done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    refs_ = cohort(paired, refs)
    eligible = []
    for i in range(1, 501):
        st = checked(paths, files[1], i)
        if st["unseen"] and st["population"] == "other":
            eligible.append(i)
    if len(eligible) != 93:
        raise ValueError("Wrong denominator")
    # Exercise the first eight count-eligible designs before expanding.
    candidates = [
        i
        for i in eligible
        if any(checked(paths, files[1], i)[m]["any"]["stitches"] for m in ARMS)
    ]
    sealed = {}
    rows = []
    for i in candidates[:8] if first else eligible:
        f = out / f"case_{i:03d}.json"
        b, st, d, r = [
            checked(z, h, i) for (z, _), h in zip(sources, files, strict=True)
        ]
        if not (
            st["input"] == d["input"] == r["base"] == files[0][f.name]
            and r["input"] == files[2][f.name]
            and r["path"] == files[1][f.name]
        ):
            raise ValueError("Unpaired")
        data = audit(
            i,
            refs_[i - 1],
            b,
            st,
            d,
            r,
            (net, x[i - 1 : i], cls, layers["independent"], vec, nets),
        )
        record_json(
            f,
            json.loads(
                compact(
                    {
                        "rank": i,
                        "source": stamp,
                        "input": [h[f.name] for h in files],
                        **data,
                    }
                )
            ),
        )
        sealed[f.name] = digest(f)
        rows.append(data["paths"])
        if len(rows) % 10 == 0:
            print(len(rows), flush=True)
    finish(out, "first" if first else "all", sealed, {"coverage.csv": summarize(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "folder",
        "prior",
        "trained",
        "pred",
        "paths",
        "draw",
        "endpoint",
        "paired",
        "refs",
        "out",
    ):
        ap.add_argument(key, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
