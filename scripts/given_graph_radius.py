"""Conditional geometry diagnostic. Reference actions and declarations are privileged."""

import argparse
import json
from pathlib import Path

import numpy as np
from anonymous_pattern import SCALE, draw, supervision
from audit_anonymous_prefix import sources
from audit_stitch_novelty import records
from compare_visible_repairs import pair
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from probe_free_boundary import radius
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

ARMS = ("joint", "plain")
FIELDS = (
    "valid",
    "generation_rejected",
    "seams",
    "over",
    "raw_ok",
    "cut_fail",
    "fixed",
    "free",
    "free_only",
    "cut_witness",
    "within_20",
    "within_50",
    "infeasible",
    "vertex_um",
)


def ground(obj, tokens):
    g, t, _, _, _, order, codes = supervision(obj)
    if t != tokens:
        raise ValueError("Wrong reference actions")
    _, ops, err = parse_output(
        compact({**g, "relations": [codes[k] for k in order]}), "program"
    )
    if err or not ops or len(ops) != len(g["stitches"]):
        raise ValueError("Missing independent operation")
    return g, ops


def flags(fixed, free):
    if fixed is not None and (free is None or free > fixed + 1e-4):
        raise ValueError("Feasible set shrank")

    def within(x, r):
        return int(x is not None and x <= r + 1e-5)

    a, b = within(fixed, 10), within(free, 10)
    if a > b:
        raise ValueError("Inconsistent boundary")
    return {
        "fixed": a,
        "free": b,
        "free_only": b - a,
        "within_20": within(free, 20),
        "within_50": within(free, 50),
        "infeasible": int(free is None),
    }


def assess(obj, g, ops):
    v = dict.fromkeys(FIELDS, 0)
    if obj["stitches"] != g["stitches"] or [pair(*t[1:3]) for t in ops] != sorted(
        pair(*s[:2]) for s in obj["stitches"]
    ):
        raise ValueError("Changed graph")
    try:
        p = parse_output(compact(obj), "geometry")[0]
    except ERRORS as exc:
        v["generation_rejected"] = 1
        return v, {"reason": str(exc)}
    error = []
    for pred, gt in zip(obj["panels"], g["panels"], strict=True):
        if pred["name"] != gt["name"] or len(pred["verts"]) != len(gt["verts"]):
            raise ValueError("Moved reference index")
        error.extend(
            np.linalg.norm(np.asarray(pred["verts"]) - np.asarray(gt["verts"]), axis=1)
        )
    bad = [j for j, op in enumerate(ops) if residual(p, op) > 3]
    v.update(
        valid=1,
        seams=len(ops),
        over=len(bad),
        raw_ok=int(not bad),
        cut_fail=int(bool(failures(p))),
        vertex_um=round(1000 * np.mean(error)),
    )
    fixed = radius(p, ops, False)
    free = radius(p, ops, True)
    v.update(
        flags(
            None if fixed is None else fixed["radius"],
            None if free is None else free["radius"],
        )
    )
    if v["free"]:
        v["cut_witness"] = int(not failures(restore(p, free)))
    return v, {"fixed": fixed, "free": free, "bad": bad}


def render(net, image, tokens):
    import torch
    from predict_anonymous import trajectory

    with torch.no_grad():
        _, k, x, *_ = net(image, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    return draw(
        tokens, k[0].argmax(1).tolist(), np.sinh(x[0].numpy().astype(float)) * SCALE
    )[0]


def networks(features, data, serial, plain):
    import torch
    from mate_image_features import load
    from predict_anonymous import models_and_data
    from train_serial_plain import Plain, provenance

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models, img, proofs = models_and_data(features, data, serial)
    cfg = provenance(features, data, serial)
    proof = read(plain / "done.json")
    path = plain / "final.pt"
    if (
        cfg["pilot"]
        or len(img) != 500
        or read(plain / "protocol.json") != cfg
        or proof["source"] != digest(plain / "protocol.json")
        or proof["weights"] != digest(path)
        or len(proof["history"]) != cfg["inputs"]["epochs"]
    ):
        raise ValueError("Changed training")
    state = torch.load(path, map_location="cpu", weights_only=True)
    x = torch.from_numpy(load(features, "val", False))
    if not torch.equal(img, ((x - state["mean"]) / state["std"]).clamp(-5, 5)):
        raise ValueError("Changed image features")
    net = Plain(img.shape[1])
    net.load_state_dict(state["net"])
    return (
        {"plain": net.eval(), "joint": models["program"]},
        img,
        {"plain": digest(plain / "done.json"), "joint": proofs["program"]},
    )


def summary(rows):
    table = []
    for tag, group in groups(rows):
        for arm in ARMS:
            totals = {k: sum(r[arm][k] for r in group) for k in FIELDS}
            if totals["valid"] + totals["generation_rejected"] != len(group):
                raise ValueError("Missing designs")
            totals["vertex_um"] = (
                round(totals["vertex_um"] / totals["valid"]) if totals["valid"] else ""
            )
            table.append(dict(support=tag, n=len(group), arm=arm, **totals))
    return table


def run(paired, features, data, serial, plain, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    n = 8 if first else 500
    path = paired / "program.val.jsonl"
    if digest(path) != read(paired / "paired.json")["val"]["program"]["sha256"]:
        raise ValueError("Reference records changed")
    examples = sources(paired, data, n)
    models, images, proof = networks(features, data, serial, plain)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": digest(paired / "paired.json"),
            "data": digest(data / "protocol.json"),
            "models": proof,
            "helpers": signature(
                (
                    "anonymous_pattern",
                    "audit_anonymous_prefix",
                    "train_serial_plain",
                    "predict_anonymous",
                    "score_stitch_program",
                    "probe_free_boundary",
                    "free_boundary_lengths",
                    "guard_cut_geometry",
                )
            ),
        },
    )
    rows = []
    files = {}
    a = list(records(path))
    b = list(records(paired / "geometry.val.jsonl"))
    if len(a) != 500 or len(b) != 500:
        raise ValueError("Lost validation designs")
    for i, s in enumerate(examples, 1):
        if i != s["rank"] or any(
            a[i - 1][k] != b[i - 1][k]
            for k in ("images", "garment_id", "design_id", "split")
        ):
            raise ValueError("Changed sample order")
        fn = out / f"case_{i:03d}.json"
        if not fn.exists():
            drawings = {
                m: render(models[m], images[i - 1 : i], s["tokens"]) for m in ARMS
            }
            g, ops = ground(json.loads(target_of(a[i - 1])), s["tokens"])
            item = {"rank": i, "unseen": s["unseen"], "paths": {}, "drawings": drawings}
            for arm in ARMS:
                item[arm], item["paths"][arm] = assess(drawings[arm], g, ops)
            record_json(fn, json.loads(compact(item)))
        item = read(fn)
        if item["rank"] != i or item["unseen"] != s["unseen"]:
            raise ValueError("Wrong resume")
        rows.append({k: item[k] for k in ("rank", "unseen", *ARMS)})
        files[fn.name] = digest(fn)
        if i % 20 == 0:
            print("case", i, flush=True)
    dest = out / ("first" if first else "all")
    dest.mkdir(exist_ok=True)
    table = summary(rows)
    write(dest / "summary.csv", table)
    record_json(
        dest / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", n, len(table), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "features", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
