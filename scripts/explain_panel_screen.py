"""Trace mistakes on the sealed resize proposals by individual seam cause."""

import argparse
import sys
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest
from score_stitch_program import parse_output
from screen_panel_edits import SOURCES, accepts, keys, lengths, resize

from sewable.gen.stitch_program import compact, expand


def reason(oracle, pred):
    if oracle[0] != pred[0]:
        return oracle[0] + "_as_" + pred[0]
    if pred[0] == "seam_equal":
        raise ValueError("Equality decisions cannot differ")
    return pred[0] + ("_side" if tuple(oracle[1]) != tuple(pred[1]) else "_amount")


def explain(truth, program, lens, expected, actual):
    if keys(truth) != keys(program) or expected == actual:
        raise ValueError("Unpaired or correct")
    if (accepts(truth, lens), accepts(program, lens)) != (expected, actual):
        raise ValueError("Different decision")
    ref = {pair(*o[1:3]): o for o in truth}
    causes = set()
    for op in program:
        r = ref[pair(*op[1:3])]
        if accepts([r], lens) != accepts([op], lens):
            causes.add(reason(r, op))
    if not causes:
        raise ValueError("Unexplained")
    return "_and_".join(sorted(causes))


def run(root, published):
    meta, rows = inputs(root / "panel_screen", "all", "screen_panel_edits")
    src = {k: inputs(root / k, "all", s)[1] for k, s in SOURCES.items()}
    if meta["sources"] != {k: digest(root / k / "all/done.json") for k in src}:
        raise ValueError("Changed parent")
    summary = Counter()
    parents = Counter()
    for i in range(1, 501):
        d = checked(root / "panel_screen", rows, i)
        if not d["edits"]:
            continue
        if any(d["input"][k] != v[f"case_{i:03d}.json"] for k, v in src.items()):
            raise ValueError("Unpaired")
        b, g, j = [
            checked(root / k, src[k], i) for k in ("draw", "garments", "joint_ease")
        ]
        owner = b["owners"]["joint"]
        entry = b["drawings"][owner]["entries"]["separate"]
        obj = entry["drawing"]["geometry"]
        p = restore(
            parse_output(compact(obj), "geometry")[0], **entry["solution"]["step"]
        )
        oracle = g["proof"][owner]["initial"]["ops"]
        addrs = {v for k in keys(oracle) for v in k}
        methods = ("interval", "separate", "ease_count", "categorical", "lookup")
        prog = {k: expand(obj, j["policies"][k]) for k in methods}
        seen = set()
        for e in d["edits"]:
            errors = [k for k in methods if e["allowed"] != e["approvals"][k]]
            if not errors:
                continue
            if e["cut"]:
                raise ValueError("Cutter should block")
            q = resize(p, e["panel"], e["axis"], e["sign"])
            lens = lengths(q, addrs)
            for k in errors:
                cause = explain(oracle, prog[k], lens, e["allowed"], e["approvals"][k])
                key = (k, "miss" if e["allowed"] else "false", cause)
                summary[key] += 1
                seen.add(key)
        parents.update(seen)
    data = render(
        [
            {
                "method": k,
                "metric": m,
                "cause": c,
                "edits": n,
                "parents": parents[k, m, c],
            }
            for (k, m, c), n in sorted(summary.items())
        ]
    )
    if published and Path("reports/panel_screen_causes.csv").read_bytes() != data:
        raise ValueError("Changed causes")
    sys.stdout.buffer.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
