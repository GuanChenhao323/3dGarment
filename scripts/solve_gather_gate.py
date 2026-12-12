"""Choose executable gathers from directed class confidence and conditional length risk."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import decode_rule
from free_pair_readout import project
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from protected_projection import refine
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_protected_projection import plans
from train_pair_readout import addresses, backbone, encode, inputs

from sewable.gen.stitch_program import compact

ARMS = ("majority", "coverage")


def gate(confidence, length, grid, prob, idx):
    """Compare an ideal median projection with a conservative equality fallback."""
    v, w = np.array(grid), np.array(prob)
    if (
        not 0 <= confidence <= 1
        or not np.isfinite(length)
        or length < 0
        or v.ndim != 1
        or w.shape != v.shape
        or not np.isfinite(v).all()
        or np.any(v <= 1)
        or np.any(np.diff(v) <= 0)
        or not np.isfinite(w).all()
        or (w < 0).any()
        or abs(w.sum() - 1) > 1e-6
        or idx != np.searchsorted(w.cumsum(), 0.5)
    ):
        raise ValueError("Invalid prediction")
    mass = min(1.0, float(w[np.abs(v[idx] / v - 1) * length <= 3.0].sum()))
    return {
        "confidence": confidence,
        "mass": mass,
        "majority": confidence > 0.5,
        "coverage": confidence * mass > 1 - confidence,
    }


def selected(g, codes, choices, grid, keep):
    ids = set(keep)
    if len(ids) != len(keep) or not ids <= {c["index"] for c in choices}:
        raise ValueError("Invalid selection")
    return plans(
        g,
        [t if i in ids else 0 for i, t in enumerate(codes)],
        [c for c in choices if c["index"] in ids],
        grid,
    )


@torch.no_grad()
def solve(net, head, x, d, path, rules, draw, grid):
    if (
        len({v["rank"] for v in (d, rules, draw)}) != 1
        or len({v["status"] for v in (d, rules, draw)}) != 1
    ):
        raise ValueError("Inconsistent case")
    result = {
        "rank": d["rank"],
        "status": d["status"],
        "gates": [],
        "arms": {},
        "new": {},
    }
    if d["status"] != "ok":
        return result
    obj = d["geometry"]
    codes = rules["program"]
    choices = draw["choices"]
    plans(obj, codes, choices, grid)
    tokens = path["actions"]
    h, _, _ = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    scores = head(inputs(h[0], addresses(tokens), False))
    if [decode_rule(t) for t in scores.numpy()] != codes:
        raise ValueError("Changed program")
    prob = scores[:, :5].double().softmax(1).numpy()
    for c in choices:
        j = c["index"]
        confidence = float(prob[j, 3 + codes[j][1]])
        result["gates"].append(
            dict(index=j, **gate(confidence, c["length"], grid, c["prob"], c["ids"][0]))
        )
    cache = {}
    for m in ARMS:
        keep = tuple(v["index"] for v in result["gates"] if v[m])
        if not keep:
            key = "equal_count"
        elif len(keep) == len(choices):
            key = "median_count"
        elif keep in cache:
            key = cache[keep]
        else:
            key = cache[keep] = m
            ops, weights = selected(obj, codes, choices, grid, keep)
            p = parse_output(compact(obj), "geometry")[0]
            anchor = project({m: ops}, p)[m]
            better = refine(p, ops, anchor, weights, grid, False)
            result["new"][m] = {"anchor": anchor, "refine": better}
        result["arms"][m] = {"keep": list(keep), "use": key}
    return result


def run(features, data, serial, plain, pred, fit, rules, draw, solved, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    head = heads(fit, plain, cfg)["program"]
    src = read(pred / "sealed.json")
    rs = read(rules / "sealed.json")
    ds = read(draw / "protocol.json")
    dc = read(draw / "done.json")
    sp = read(solved / "protocol.json")
    lock = read(solved / "done.json")
    if (
        src["fit"] != digest(plain / "done.json")
        or src["paired"] != cfg["paired"]
        or any(src["files"][k] != digest(pred / k) for k in ("draw.json", "paths.json"))
        or rs["fit"] != digest(fit / "done.json")
        or rs["source"] != digest(pred / "sealed.json")
        or rs["rules"] != digest(rules / "rules.json")
        or ds["source"] != digest(rules / "sealed.json")
        or dc["source"] != digest(draw / "protocol.json")
        or sp["source"] != digest(draw / "done.json")
        or lock["source"] != digest(solved / "protocol.json")
        or sp["helpers"] != signature(sp["helpers"])
        or sp["code"]
        != digest(Path(__file__).with_name("solve_protected_projection.py"))
        or cfg["pilot"]
    ):
        raise ValueError("Different archive")
    drawings, paths, codes = (
        read(pred / "draw.json"),
        read(pred / "paths.json"),
        read(rules / "rules.json"),
    )
    if (
        not len(x)
        == len(drawings)
        == len(paths)
        == len(codes)
        == len(lock["files"])
        == 500
    ):
        raise ValueError("Changed split")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(solved / "done.json"),
            "helpers": signature(
                (
                    "solve_protected_projection",
                    "predict_pair_readout",
                    "train_pair_readout",
                    "anonymous_pattern",
                    "predict_anonymous",
                    "protected_projection",
                    "free_pair_readout",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    n = 0
    for i in range(8 if first else 500):
        name = f"case_{i + 1:03d}.json"
        if (
            dc["files"][name] != digest(draw / name)
            or lock["files"][name] != digest(solved / name)
            or read(solved / name)["source"] != dc["files"][name]
        ):
            raise ValueError("Changed parent")
        dest = out / name
        if not dest.exists():
            row = solve(
                net,
                head,
                x[i : i + 1],
                drawings[i],
                paths[i],
                codes[i],
                read(draw / name),
                ds["grid"],
            )
            record_json(dest, json.loads(compact(dict(**row, source=stamp))))
        row = read(dest)
        if row["source"] != stamp or row["rank"] != i + 1:
            raise ValueError("Wrong output")
        n += len(row["new"])
        files[name] = digest(dest)
        if (i + 1) % 100 == 0:
            print(i + 1, n, flush=True)
    record_json(
        out / ("first.json" if first else "done.json"),
        {"source": stamp, "files": files},
    )
    print("complete", len(files), n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "pred",
        "fit",
        "rules",
        "draw",
        "solved",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
