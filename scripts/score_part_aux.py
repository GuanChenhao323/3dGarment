"""Score autonomous image-to-stitch generation after training-only part supervision."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_prefix_addresses import analyze
from beam_prefix import choices
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_part_aux import helpers
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_assignment import METRICS
from score_joint_runs import effect
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import structure
from summarize_visual_mates import interval
from train_joint_assignment import MODES, strip
from train_part_aux import STREAMS

POLICIES = ("greedy", "mean", "any")
VARIANTS = (*STREAMS, *("joint_" + m for m in STREAMS))
TESTS = (
    ("both", "plain"),
    ("identity", "plain"),
    ("degree", "plain"),
    ("both", "identity"),
    ("both", "degree"),
    ("joint_both", "joint_plain"),
    ("joint_identity", "joint_plain"),
    ("joint_degree", "joint_plain"),
)


def reduce_paths(one, beam, index):
    empty = dict.fromkeys(METRICS, 0)
    return {
        "greedy": one[0] if one else empty,
        "mean": beam[index] if index is not None else empty,
        "any": {k: max((v[k] for v in beam), default=0) for k in METRICS},
    }


def evaluate(item, t, target):
    out = {}
    cache = {}

    def grade(a):
        key = tuple(a)
        if key not in cache:
            r = analyze(a, t, target)
            cache[key] = {k: r[k] for k in METRICS}
        return cache[key]

    for m in STREAMS:
        block = item[m]
        one, beam = block["one"], block["beam"]
        if len(one) > 1 or len(beam) > 8 or block["picks"] != choices(beam):
            raise ValueError("Bad selection")
        for p in one + beam:
            erased = strip(p["actions"])
            if any(strip(p[k]) != erased for k in MODES):
                raise ValueError("Changed positions")
        for tag, k in ((m, "actions"), ("joint_" + m, "joint")):
            out[tag] = reduce_paths(
                [grade(p[k]) for p in one],
                [grade(p[k]) for p in beam],
                block["picks"]["mean"],
            )
    return out


def summarize(rows):
    table = []
    tests = []
    for name, g in [*groups(rows), ("new_order", [r for r in rows if r["novel"]])]:
        if not g:
            continue
        for s in POLICIES:
            for m in VARIANTS:
                table.append(
                    {
                        "support": name,
                        "method": s + "_" + m,
                        "n": len(g),
                        **{k: sum(r[m][s][k] for r in g) for k in METRICS},
                    }
                )
            for m, b in TESTS:
                keys = ("degrees", "oriented", "rings", "exact")
                d = np.array([[r[m][s][k] - r[b][s][k] for k in keys] for r in g])
                for k, col, ci in zip(keys, d.T, interval(d), strict=True):
                    tests.append(effect(name, s + "_" + m, s + "_" + b, k, col, ci))
    return {"summary.csv": table, "pairs.csv": tests}


def run(paired, refs, pred, probe, original, prior, out, first):
    part = "first" if first else "all"
    n = 8 if first else 500
    pm = read(pred / "protocol.json")
    before = sealed(original, part)
    if not pm["small"]:
        oldmeta, oldfiles = inputs(prior, "all", "score_position_stream")
        if (
            oldmeta["probe"] != digest(probe / "protocol.json")
            or oldmeta["pred"] != digest(original / "protocol.json")
            or oldmeta["refs"] != digest(refs)
        ):
            raise ValueError("Wrong prior")
    elif not first:
        raise ValueError("Smoke only")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["original"] != digest(original / "protocol.json")
        or read(pred / ("input_" + part + ".json"))
        != {
            "source": digest(pred / "protocol.json"),
            "prior": digest(original / part / "done.json"),
        }
        or pm["paired"] != digest(paired / "paired.json")
        or pm["helpers"] != helpers()
        or read(probe / "protocol.json")["refs"] != digest(refs)
        or read(probe / "protocol.json")["code"]
        != digest(Path(__file__).with_name("probe_panel_order.py"))
    ):
        raise ValueError("Changed inputs")
    pf = sealed(pred, part)
    if len(pf) != n:
        raise ValueError("Incomplete predictions")
    gf = sealed(probe, part)
    cases = cohort(paired, refs)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "score_joint_assignment",
                    "audit_prefix_addresses",
                    "predict_part_aux",
                    "compare_vertex_transfer",
                    "train_part_aux",
                    "train_joint_assignment",
                    "score_coupled_images",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "score_prefix_beam",
                )
            ),
            "pred": digest(pred / "protocol.json"),
            "prior": None if pm["small"] else digest(prior / "all/done.json"),
            "probe": digest(probe / "protocol.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {
            "source": stamp,
            "pred": digest(pred / part / "done.json"),
            "probe": digest(probe / part / "done.json"),
        },
    )
    rows = []
    files = {}
    for i, ref in enumerate(cases[:n], 1):
        v = checked(pred, pf, i)
        old = checked(probe, gf, i)
        t = old["actions"]["all"]
        target = structure(json.loads(ref["geometry_text"]))
        if not analyze(t, t, target)["exact"]:
            raise ValueError("Reference mismatch")
        if (
            v["input"] != before[f"case_{i:03d}.json"]
            or v["plain"] != checked(original, before, i)["dense"]
        ):
            raise ValueError("Changed baseline")
        row = {
            "rank": i,
            "source": stamp,
            "novel": old["novel"],
            "unseen": old["unseen"],
            "input": pf[f"case_{i:03d}.json"],
            **evaluate(v, t, target),
        }
        if not pm["small"]:
            archive = checked(prior, oldfiles, i)
            if (
                archive["raw"] != row["plain"]
                or archive["dense"] != row["joint_plain"]
                or any(archive[k] != row[k] for k in ("rank", "novel", "unseen"))
            ):
                raise ValueError("Baseline mismatch")
        f = out / f"case_{i:03d}.json"
        record_json(f, row)
        rows.append(row)
        files[f.name] = digest(f)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "pred", "probe", "original", "prior", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
