"""Blind completion and projection on the original guided drawings."""

import argparse
import json
from pathlib import Path

from add_ease_instructions import attach
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from local_ease_graph import learn, predict
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import compact


def generate(d, model):
    e = d["entry"]
    if e["status"] != "ok":
        return {}
    seq = d["beam"][d["pick"]]["actions"]
    links, programs, freq = predict(seq, model)
    owner = e["owners"]["learned"]
    draft = e["drafts"][owner]
    if draft["geometry"]["stitches"] != links:
        raise ValueError("Different generated addresses")
    old = e["rules"]["learned"]
    rules = {m: attach(old, v) for m, v in programs.items()}
    unique = {compact(old): "original"}
    changed = {}
    alias = {}
    for m, r in rules.items():
        if compact(r) not in unique:
            unique[compact(r)] = m
            changed[m] = r
        alias[m] = unique[compact(r)]
    steps = solve(draft, changed) if changed else {}
    if set(steps) != set(changed):
        raise ValueError("Incomplete solver outputs")
    return {"freq": freq, "rules": rules, "alias": alias, "steps": steps}


def run(data, baseline, draw, out, stage):
    cfg, files = inputs(draw, "all", "draw_contact_counts")
    prior, _ = inputs(baseline, "all", "draw_role_amount")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg["baseline"] != digest(baseline / "all/done.json")
        or prior["training"] != digest(data / "protocol.json")
    ):
        raise ValueError("Different training data")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "training": prior["training"],
            "draw": digest(draw / "all/done.json"),
            "helpers": signature(
                (
                    "local_ease_graph",
                    "read_seam_neighborhoods",
                    "score_anonymous_beam",
                    "action_lookup",
                    "add_ease_instructions",
                    "predict_receiver",
                    "free_pair_readout",
                    "free_boundary_lengths",
                    "draw_port_stream",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if stage != "small" and read(out / "small/done.json")["source"] != stamp:
        raise ValueError("Missing small run")
    prev = read(out / "first/done.json") if stage == "all" else None
    model = learn(data, stage == "small")
    print("trained", sum(model[2].values()), len(model[1]), flush=True)
    result = {}
    for i in range(113, 501 if stage == "all" else 121):
        name = f"case_{i:03d}.json"
        if prev and i <= 120:
            checked(out, prev["files"], i)
        else:
            row = checked(draw, files, i)
            path = "small_" + name if stage == "small" else name
            record_json(
                out / path,
                json.loads(
                    compact(
                        {
                            "rank": i,
                            "source": stamp,
                            "input": files[name],
                            "result": generate(row, model),
                        }
                    )
                ),
            )
            name = path
        result[name] = digest(out / name)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, stage, result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "baseline", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("stage", choices=("small", "first", "all"))
    run(**vars(ap.parse_args()))
