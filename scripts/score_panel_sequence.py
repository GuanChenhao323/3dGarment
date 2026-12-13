"""Compare generated panel and edge class sequences on the fixed structural tests."""

import argparse
import json
from pathlib import Path

import numpy as np
from anonymous_pattern import CLOSE
from audit_prefix_addresses import analyze
from beam_prefix import choices
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_panel_sequence import distinct, helpers
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_assignment import METRICS
from score_joint_runs import effect
from score_position_stream import reduce_paths
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import structure
from summarize_visual_mates import interval
from train_joint_assignment import MODES, strip
from train_panel_sequence import STREAMS

POLICIES = ("greedy", "mean", "any")
VARIANTS = ("edge", "mixed", "sep_edge", "sep_mixed", "raw", "classes", "dense")
TESTS = (
    ("mixed", "edge"),
    ("sep_mixed", "sep_edge"),
    ("mixed", "classes"),
    ("mixed", "raw"),
    ("edge", "classes"),
    ("mixed", "dense"),
)
COUNTS = ("panels", "literal", "novel")


def metrics(item, t, target, bank):
    cache = {}

    def grade(a):
        key = tuple(a)
        if key not in cache:
            r = analyze(a, t, target)
            cache[key] = {k: r[k] for k in METRICS}
        return cache[key]

    result = {}
    details = {}
    for m in STREAMS:
        block = item[m]
        one, beam = block["one"], block["beam"]
        if (
            len(one) > 1
            or not 0 <= block["duplicates"] <= 8 - len(beam)
            or block["picks"] != choices(beam)
        ):
            raise ValueError("Bad selection")
        for seq in (one, beam):
            replay, dups = distinct([(p["tokens"], p["logp"]) for p in seq], bank)
            if dups or any(
                any(p[k] != v for k, v in q.items())
                for p, q in zip(seq, replay, strict=True)
            ):
                raise ValueError("Altered panel archive")
        for p in one + beam:
            if any(strip(p[k]) != p["actions"] for k in MODES) or (
                m == "edge" and p["literal"] != p["panels"]
            ):
                raise ValueError("Changed classes")
        idx = block["picks"]["mean"]
        for arm, k in ((m, "joint"), ("sep_" + m, "separate")):
            result[arm] = reduce_paths(
                [grade(p[k]) for p in one], [grade(p[k]) for p in beam], idx
            )
        details[m] = {}
        for policy, paths in (
            ("greedy", one),
            ("mean", [] if idx is None else [beam[idx]]),
            ("any", beam),
        ):
            details[m][policy] = {
                "candidates": len(paths),
                "duplicate_paths": block["duplicates"] if policy == "any" else 0,
                "steps": sum(len(p["tokens"]) for p in paths),
                "expanded": sum(len(p["actions"]) for p in paths),
                "literal_designs": int(any(p["literal"] for p in paths)),
                "novel_designs": int(any(p["novel"] for p in paths)),
                "novel_exact": int(
                    any(p["novel"] and grade(p["joint"])["exact"] for p in paths)
                ),
                "class_match": int(any(p["actions"] == strip(t) for p in paths)),
                **{k: sum(p[k] for p in paths) for k in COUNTS},
            }
    return {**result, "detail": details}


def summarize(rows):
    table = []
    tests = []
    details = []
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
            for m in STREAMS:
                d = [r["detail"][m][s] for r in g]
                details.append(
                    {
                        "support": name,
                        "method": s + "_" + m,
                        "n": len(g),
                        **{k: sum(r[k] for r in d) for k in d[0]},
                    }
                )
            for m, b in TESTS:
                keys = ("degrees", "oriented", "rings", "exact")
                d = np.array([[r[m][s][k] - r[b][s][k] for k in keys] for r in g])
                for k, col, ci in zip(keys, d.T, interval(d), strict=True):
                    tests.append(effect(name, s + "_" + m, s + "_" + b, k, col, ci))
    return {"summary.csv": table, "pairs.csv": tests, "paths.csv": details}


def run(paired, refs, pred, probe, previous, stream, out, first):
    part = "first" if first else "all"
    n = 8 if first else 500
    pm = read(pred / "protocol.json")
    om, of = inputs(previous, "all", "score_position_stream")
    meta = read(stream / "protocol.json")
    bank = {CLOSE + 1 + i: tuple(w) for i, w in enumerate(meta["words"])}
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or (pm["small"] and not first)
        or pm["stream"] != digest(stream / "done.json")
        or read(stream / "done.json")["source"] != digest(stream / "protocol.json")
        or om["refs"] != digest(refs)
        or om["probe"] != digest(probe / "protocol.json")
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
                    "predict_panel_sequence",
                    "score_position_stream",
                    "train_joint_assignment",
                    "audit_panel_words",
                    "compare_vertex_transfer",
                    "score_coupled_images",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "score_prefix_beam",
                )
            ),
            "pred": digest(pred / "protocol.json"),
            "previous": digest(previous / "all/done.json"),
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
        archive = checked(previous, of, i)
        if any(old[k] != archive[k] for k in ("rank", "novel", "unseen")):
            raise ValueError("Wrong controls")
        row = {
            "rank": i,
            "source": stamp,
            "novel": old["novel"],
            "unseen": old["unseen"],
            **metrics(v, t, target, bank),
            **{k: archive[k] for k in ("raw", "classes", "dense")},
            "input": pf[f"case_{i:03d}.json"],
        }
        f = out / f"case_{i:03d}.json"
        record_json(f, row)
        rows.append(row)
        files[f.name] = digest(f)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "pred", "probe", "previous", "stream", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
