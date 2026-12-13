"""Measure the effect of unique encoding and of forbidding literal panels."""

import argparse
import json
from pathlib import Path

import numpy as np
from anonymous_pattern import CLOSE
from audit_prefix_addresses import analyze
from beam_prefix import choices
from compare_vertex_transfer import inputs
from decode_unique_panel import MODES as STREAMS
from decode_unique_panel import helpers
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_assignment import METRICS
from score_joint_runs import effect
from score_panel_sequence import metrics
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import structure
from summarize_visual_mates import interval

POLICIES = ("greedy", "mean", "any")
VARIANTS = ("edge", "mixed", "unique", "closed", "sep_unique", "sep_closed", "raw")
TESTS = (
    ("unique", "mixed"),
    ("closed", "mixed"),
    ("unique", "closed"),
    ("unique", "edge"),
    ("unique", "raw"),
)


def intervene(v, t, target, bank):
    # Grade through the same mixed slot. There is no edge model in these new runs.
    empty = {"one": [], "beam": [], "picks": choices([]), "duplicates": 0}
    result = {"detail": {}}
    for m in STREAMS:
        r = v[m]
        if r["duplicates"] or any(
            p["literal"] != p["novel"] or (m == "closed" and p["novel"])
            for p in r["one"] + r["beam"]
        ):
            raise ValueError("Redundant path")
        scored = metrics({"mixed": r, "edge": empty}, t, target, bank)
        result[m] = scored["mixed"]
        result["sep_" + m] = scored["sep_mixed"]
        result["detail"][m] = scored["detail"]["mixed"]
    return result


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


def run(paired, refs, pred, probe, previous, original, stream, out, first):
    part = "first" if first else "all"
    n = 8 if first else 500
    pm = read(pred / "protocol.json")
    om, of = inputs(previous, "all", "score_panel_sequence")
    op = read(original / "protocol.json")
    if om["pred"] != digest(original / "protocol.json") or any(
        pm[k] != op[k] for k in ("stream", "fit", "paired", "small")
    ):
        raise ValueError("Changed weights")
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
                    "decode_unique_panel",
                    "score_panel_sequence",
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
            **intervene(v, t, target, bank),
            **{k: archive[k] for k in ("raw", "edge", "mixed")},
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
    for k in (
        "paired",
        "refs",
        "pred",
        "probe",
        "previous",
        "original",
        "stream",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
