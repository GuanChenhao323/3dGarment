"""Grade each regenerated drawing independently and keep the original seam addresses too."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from audit_opening_bits import counts
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_completed_pairs import unpack_one
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RAW, RULES, evaluate
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_live_address import cohorts
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval
from train_signed_feed import MODES

from sewable.gen.stitch_program import compact

NAMES = ("prior", *MODES)
TESTS = (
    ("coupled", "separate"),
    ("coupled", "measured"),
    ("coupled", "prior"),
    ("separate", "prior"),
)
METRICS = (
    "verified",
    "exact_verified",
    "complete",
    "t2",
    "strict",
    "over",
    "iou_ppm",
    "f1_ppm",
    "pinned_over",
    "pinned_harm",
    "donor",
    "fp",
    "fn",
    "useful",
)


def anchored(entry, anchor, baseline):
    ops = anchor["ops"] if anchor else []
    d = entry["drawing"]
    valid = d["status"] == "ok"
    z = (
        counts(d["geometry"]["stitches"], ops, entry["rules"])
        if valid
        else counts([], [], [])
    )
    if len(ops) != z.pop("matched") or bool(ops) and not valid:
        raise ValueError("Changed anchors")
    z.update(
        pinned=len(ops),
        pinned_over=0,
        pinned_fix=0,
        pinned_harm=0,
        useful=0,
        nonmodal=0,
        nonmodal_donor=0,
        nonmodal_hit=0,
    )
    if not valid:
        return z, set()
    if entry["solution"]["status"] != "ok":
        raise ValueError("Cannot compare missing projection")
    q = restore(
        parse_output(compact(d["geometry"]), "geometry")[0], **entry["solution"]["step"]
    )
    bad = {i for i, op in enumerate(ops) if residual(q, op) > 3}
    if baseline is None:
        baseline = bad
    z.update(
        pinned_over=len(bad),
        pinned_fix=len(baseline - bad),
        pinned_harm=len(bad - baseline),
    )
    lookup = {
        pair(*s[:2]): (s, c)
        for s, c in zip(d["geometry"]["stitches"], entry["rules"], strict=True)
    }
    for i, o in enumerate(ops):
        if o[0] != "gather":
            continue
        s, c = lookup[pair(*o[1:3])]
        correct = bool(c) and tuple(s[c[1]]) == tuple(o[1])
        hit = correct and i not in bad
        z["useful"] += int(hit)
        if abs(o[3] - 1.1) > 1e-6:
            z["nonmodal"] += 1
            z["nonmodal_donor"] += int(correct)
            z["nonmodal_hit"] += int(hit)
    return z, bad


def grade_path(block, truth, target, ref, exact, base, anchor):
    scores = {}
    proof = {}
    initial = None
    for k in NAMES:
        owner = block["owners"][k]
        if owner != k:
            scores[k] = scores[owner]
            proof[k] = {"reuse": owner}
            continue
        e = block["entries"][k]
        if k == "prior":
            v = base
        else:
            result, tr = evaluate(
                ref,
                target,
                truth,
                {
                    "drawing": e["drawing"],
                    "solutions": dict.fromkeys(RULES, e["solution"]),
                },
                exact,
            )
            proof[k] = tr
            v = unpack_one(result, "program")
        z, bad = anchored(e, anchor, initial)
        if k == "prior":
            initial = bad
            if v["over"] != len(bad) or v["matched"] != z["pinned"]:
                raise ValueError("Changed control")
        if v["valid"] != base["valid"]:
            raise ValueError("Path validity changed")
        scores[k] = {**v, **z}
    return scores, proof


def worker(task):
    f, meta, ref, draw, old, hard = task
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    truth = reference(ref)
    scores = {}
    proofs = {}
    for key, block in draw["paths"].items():
        if key == "plain":
            base = old["scores"]["late"]
            anchor = old["proof"]["late"]["initial"]
        else:
            base = hard["scores"]["teacher"]
            anchor = hard["proof"]["teacher"]["initial"]
            entry = block["entries"]["prior"]
            archived = hard["draw"]["teacher"]
            if (
                entry["rules"] != hard["rules"]
                or entry["drawing"] != archived["drawing"]
                or entry["solution"] != archived["solutions"]["program"]
            ):
                raise ValueError("Different Open")
        scores[key], proofs[key] = grade_path(
            block, truth, target, ref, meta["exact"][key], base, anchor
        )
    row = {**meta, "scores": scores}
    record_json(f, json.loads(compact({**row, "proof": proofs})))
    return f.name, digest(f), row


def report(rows, first=False):
    totals = []
    tests = []
    # The pilot also includes the first eight Open cases, with nonconsecutive ranks.
    if not first and len(rows) != 500:
        raise ValueError("Incomplete validation")
    groups = (
        [("plain", "pilot", rows)]
        if first
        else [("plain", tag, g) for tag, g in cohorts(rows)]
    )
    h = [r for r in rows if "open" in r["scores"]]
    if h:
        groups.append(("open", "unseen_other", h))
        two = [r for r in h if r["scores"]["open"]["prior"]["complete"]]
        if two:
            groups.append(("diagnostic", "unseen_other", two))
    for label, tag, g in groups:
        key = "plain" if label == "plain" else "open"
        for m in NAMES:
            seq = [r["scores"][key][m] for r in g]
            raw = aggregate([{k: v["raw_" + k] for k in RAW} for v in seq], RAW)
            extra = tuple(sorted(set(seq[0]) - set(FIELDS) - {"raw_" + k for k in RAW}))
            totals.append(
                {
                    "support": tag,
                    "policy": label,
                    "n": len(h) if label == "diagnostic" else len(seq),
                    "eligible": len(seq),
                    "method": m,
                    **{"raw_" + k: v for k, v in raw.items()},
                    **aggregate(seq, FIELDS + extra),
                }
            )
        if (
            len(rows) != 500
            or label == "diagnostic"
            or tag not in ("total", "other", "unseen_other")
        ):
            continue
        for m, b in TESTS:
            delta = np.array(
                [
                    [
                        (r["scores"][key][m][k] - r["scores"][key][b][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in g
                ]
            )
            for k, col, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                tests.append({"policy": label, **effect(tag, m, b, k, col, ci)})
    return {"summary.csv": totals, **({"pairs.csv": tests} if tests else {})}


def run(paired, refs, draw, paths, base, hard, out, first, workers):
    part = "first" if first else "all"
    args = [
        (draw, "draw_signed_feed"),
        (paths, "score_guided_openings"),
        (base, "grade_panel_vectors"),
        (hard, "evaluate_open_guidance"),
    ]
    meta, files = zip(
        *(inputs(z, part if i == 0 else "all", m) for i, (z, m) in enumerate(args)),
        strict=True,
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not meta[1]["refs"] == meta[2]["refs"] == digest(refs)
        or meta[1]["base"] != digest(base / "all/done.json")
        or meta[3]["paired"] != digest(paired / "paired.json")
        or meta[3]["paths"] != digest(paths / "all/done.json")
        or meta[3]["pred"] != meta[0]["guide"]
    ):
        raise ValueError("Mixed sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[0]["helpers"],
                **meta[2]["helpers"],
                **signature(
                    tuple(m for _, m in args)
                    + (
                        "grade_completed_pairs",
                        "grade_port_stream",
                        "audit_opening_bits",
                        "score_joint_runs",
                        "free_boundary_lengths",
                        "solve_local_seam_graph",
                        "compare_visible_repairs",
                    )
                ),
            },
            "inputs": [digest(z / "protocol.json") for z, _ in args],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    data = cohort(paired, refs)
    tasks = []
    for name in sorted(k for k in files[0] if k.startswith("case_")):
        i = int(name[5:8])
        d, p, b = [
            checked(z, h, i) for (z, _), h in zip(args[:3], files[:3], strict=True)
        ]
        h = (
            checked(hard, files[3], i)
            if p["unseen"] and p["population"] == "other"
            else None
        )
        if (
            p["base"] != files[2][name]
            or d["base"] != b["input"]
            or ("open" in d["paths"]) != bool(h)
            or (
                h
                and (
                    h["path"] != files[1][name]
                    or h["pred"] != d["guide"]
                    or d["guide"] != p["input"]
                )
            )
        ):
            raise ValueError("Changed path")
        info = {
            "source": stamp,
            "rank": i,
            "input": [r.get(name) for r in files],
            "exact": {k: p[k]["mean"]["exact"] for k in d["paths"]},
            **{k: p[k] for k in ("unseen", "novel", "population")},
        }
        tasks.append((out / name, info, data[i - 1], d, b, h))
    if not first and (len(tasks) != 500 or sum(bool(t[-1]) for t in tasks) != 93):
        raise ValueError("Missing designs")
    rows = []
    sealed = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, v, r in pool.map(worker, tasks):
            rows.append(r)
            sealed[k] = v
            if len(rows) % 25 == 0:
                print(len(rows), flush=True)
    if first:
        expected = sorted(
            set(range(1, 9)) | {int(k[5:8]) for k in sorted(meta[0]["hard"])[:8]}
        )
        if [r["rank"] for r in rows] != expected:
            raise ValueError("Wrong pilot")
    finish(out, part, sealed, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "paths", "base", "hard", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    run(**vars(ap.parse_args()))
