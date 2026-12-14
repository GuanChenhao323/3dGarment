"""Project generated 8B stitch addresses or calibration targets without independent references."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from decode_paired_development import checked_batch
from direct_gather_mode import finish
from draw_port_stream import checked
from fit_stitch_address_table import load, predict
from predict_stitch_program import batches, collect, digest, read, record_json
from score_coupled_images import displacement
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from solve_local_seam_graph import solve_local

from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

ARMS = ("geometry", "program")
POLICIES = ("equal", "length", "procedure")


def draw(text, arm, tables):
    try:
        p, emitted, reason = parse_output(text, arm)
    except ERRORS as e:
        return {"invalid": str(e)}
    g = json.loads(text)
    g.pop("relations", None)
    decisions, coverage = predict(g, tables)
    # Equality-only must replay the primary solver's canonical endpoint order.
    # Learned policies follow the emitted program convention for every operation.
    keys = sorted(pair(s.a, s.b) for s in p.stitches)
    ops = {"equal": [["seam_equal", *key] for key in keys]}
    for k, codes in decisions.items():
        ops[k] = sorted(expand(g, codes), key=lambda r: pair(*r[1:3]))
    if arm == "program":
        ops["emitted"] = emitted
    memo = {}
    variants = {}
    for k, actions in ops.items():
        if actions is None:
            variants[k] = {"status": "relation_rejected", "reason": reason}
            continue
        if [pair(*t[1:3]) for t in actions] != keys:
            raise ValueError("Different stitch addresses")
        token = compact(actions)
        if token in memo:
            variants[k] = {"owner": memo[token]}
            continue
        memo[token] = k
        try:
            q = solve_local(p, actions) if actions else p
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as e:
            variants[k] = {
                "status": "solver_failed",
                "reason": str(e),
                "operations": actions,
            }
            continue
        motion = displacement(p, q)
        if not motion <= 10.00001:
            raise ValueError("Movement budget exceeded")
        variants[k] = {
            "status": "ok",
            "operations": actions,
            "motion": motion,
            "vertices": {n: v.vertices.tolist() for n, v in q.panels.items()},
        }
    return {"coverage": coverage, "variants": variants}


def answers(data, validation, first):
    n = 8 if first else 500
    cfg = read(data / "paired.json")
    if validation is None:
        src = data / "program.val.jsonl"
        if digest(src) != cfg["val"]["program"]["sha256"]:
            raise ValueError("Different targets")
        raw = list(records(src))
        if len(raw) != 500 or any(r["split"] != "val" for r in raw):
            raise ValueError("Target mismatch")
        return raw[:n], {"program": [target_of(r) for r in raw[:n]]}, digest(src)
    root = validation / "first" if first else validation
    info = read(root / "inputs.json")
    seal = read(root / "graded.json")
    cases = info["cases"]
    if not (
        info["split"] == "val"
        and info["paired"] == digest(data / "paired.json")
        and info["source"] == cfg["val"]["geometry"]["sha256"]
        and seal["n"] == len(cases) == n
        and [c["rank"] for c in cases] == list(range(1, n + 1))
        and seal["scores"] == digest(root / "grade/scores.csv")
        and seal["protocol"] == digest(root / "grade/protocol.json")
    ):
        raise ValueError("Unsealed validation")
    results = {}
    for a in ARMS:
        spec, texts = collect(root, a, info)
        parent = read(validation / a / "protocol.json")
        if (
            parent["inputs"] != digest(validation / "inputs.json")
            or spec["n"] != n
            or spec["batch"] != 8
            or (
                first
                and spec
                != {
                    **parent,
                    "parent": parent["inputs"],
                    "n": 8,
                    "inputs": digest(root / "inputs.json"),
                }
            )
        ):
            raise ValueError("Wrong predictions")
        hashes = []
        for group in batches(cases, 8):
            name = f"batch_{group[0]['rank']:04d}.json"
            path = root / a / name
            checked_batch(group, a, read(path))
            hashes.append(digest(path))
            if hashes[-1] != digest(validation / a / name):
                raise ValueError("Stale pilot")
        if hashes != seal["batches"][a]:
            raise ValueError("Source drift")
        results[a] = texts
    return cases, results, digest(root / "graded.json")


def run(data, fit, out, validation, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Private archives")
    tables = load(data, fit, "all")
    cases, results, source = answers(data, validation, first)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "fit_stitch_address_table",
                    "compare_visible_repairs",
                    "score_coupled_images",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                    "decode_paired_development",
                    "predict_stitch_program",
                    "stitch_prefix",
                    "stitch_greedy",
                    "draw_port_stream",
                )
            ),
            "paired": digest(data / "paired.json"),
            "fit": digest(fit / "all/done.json"),
            "calibration": validation is None,
            "codec": digest(Path("sewable/gen/stitch_program.py")),
            "inputs": digest(validation / "inputs.json") if validation else source,
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "project_stitch_addresses")[1]
    files = {}
    for i, case in enumerate(cases, 1):
        name = f"case_{i:03d}.json"
        item = {a: draw(t[i - 1], a, tables) for a, t in results.items()}
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": stamp,
                    "design": case["design_id"],
                    "drawings": item,
                }
            )
        )
        if pilot and i <= 8 and checked(out, pilot, i) != row:
            raise ValueError("Pilot prediction drift")
        record_json(out / name, row)
        files[name] = digest(out / name)
        if i % 50 == 0:
            print(i, flush=True)
    part = "first" if first else "all"
    bind = part + "_source.json"
    record_json(out / bind, {"source": source})
    files[bind] = digest(out / bind)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "fit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--validation", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
