"""Blind amount ablations scored against the same learned-closure addresses."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_amount_text import ARMS
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_direct_control import aggregate
from grade_port_stream import FIELDS
from grade_stitch_vertex import as_trace
from intervene_contact_amount import (
    groups,
    measure,
    pattern,
    policy_ok,
    substitute_codes,
)
from predict_stitch_program import digest, read, record_json
from run_free_boundary import mapping_of
from score_coupled_images import cohort
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact


def mm_error(length, predicted, ratio):
    return length * abs(1 / predicted - 1 / ratio)


def assess(job):
    d, g, u, ref, stamp, hashes = job
    i = d["rank"]
    r = dict(
        rank=i,
        source=stamp,
        inputs=hashes,
        design=ref["design_id"],
        text=u["text"],
        **{k: g[k] for k in ("support", "gathers", "signed")},
    )
    start = g["scores"]["learned"]
    e = d["entry"]
    if e["status"] != u["status"]:
        raise ValueError("Different input")
    if e["status"] != "ok":
        if not start["generation_rejected"]:
            raise ValueError("Missing prediction")
        return dict(
            **r,
            target=[],
            role_ok=False,
            trace={},
            scores={key: {**start, "raw_hits": 0, "post_hits": 0} for key in ARMS},
        )
    owner = e["owners"]["learned"]
    old = e["drafts"][owner]
    stitches = old["geometry"]["stitches"]
    p = pattern(old)
    anchor = as_trace(g["proof"][owner]["initial"])
    ops = anchor["oracle"]
    base = e["rules"]["learned"]
    _, rules, target = substitute_codes(stitches, base, ops)
    q = restore(p, **e["steps"][owner]["step"])
    original = [j for j, op in enumerate(ops) if residual(q, op) > 3]
    if len(original) != start["over"] or len(ops) != start["matched"]:
        raise ValueError("Changed anchor")
    ctx = mapping_of(p, ref, anchor) if target or u["entries"] else None
    lookup = {pair(a, b): k for k, (a, b, _) in enumerate(stitches)}
    corr = {c["stitch"]: c for c in anchor["correspondence"]}
    addresses = []
    for j in target:
        op = ops[j]
        k = lookup[pair(*op[1:3])]
        c = corr[k]
        side = base[k][1]
        truth = ctx[1].seam_relation_for_stitch(*map(tuple, c["gt"]))
        if (
            c["type"] != "gather"
            or truth.type != "gather"
            or tuple(truth.args["a"]) != tuple(c["gt"][side])
            or abs(truth.args["r"] - op[3]) > 1e-8
        ):
            raise ValueError("Incorrect donor")
        addresses.append((k, ctx[0].edge(tuple(c["gt"][side])).length(), op[3]))
    scores = {}
    trace = {}
    for m in ARMS:
        key = u["owners"][m]
        if key != m:
            scores[m] = scores[key]
            trace[m] = trace[key]
            continue
        if m == "learned":
            codes = base
            v, proof, bad, dist = start, None, original, None
        else:
            z = u["entries"][m]
            codes = z["codes"]
            if not policy_ok(base, codes):
                raise ValueError("Changed donor")
            if z["draft"]["status"] != "ok":
                v = {**dict.fromkeys(FIELDS, 0), "generation_rejected": 1}
                proof = bad = dist = None
            else:
                if z["draft"]["geometry"]["stitches"] != stitches:
                    raise ValueError("Different stitches")
                v, proof, bad, dist = measure(
                    pattern(z["draft"]),
                    z["step"],
                    anchor,
                    ctx,
                    start["complete"],
                    g["signed"],
                )
        errors = [
            mm_error(length, codes[k][2], ratio) for k, length, ratio in addresses
        ]
        scores[m] = {
            **v,
            "raw_hits": sum(x <= 3 for x in errors),
            "post_hits": sum(bad is not None and j not in bad for j in target),
        }
        trace[m] = {"proof": proof, "bad": bad, "distance": dist, "errors": errors}
    return dict(
        **r, scores=scores, trace=trace, target=target, role_ok=policy_ok(base, rules)
    )


def cohorts(rows):
    yield from groups(rows)
    for flag in (0, 1):
        seq = [r for r in rows if r["text"] == flag]
        key = "available" if flag else "missing"
        yield key, seq
        yield key + "_target", [r for r in seq if r["target"]]


def tables(rows):
    totals = []
    moves = []
    metrics = ("raw_hits", "post_hits", "verified", "t2", "over", "iou_ppm", "f1_ppm")
    for support, seq in cohorts(rows):
        if not seq:
            continue
        head = {"support": support, "n": len(seq)}
        for m in ARMS:
            values = [r["scores"][m] for r in seq]
            errors = [e for r in seq if r["target"] for e in r["trace"][m]["errors"]]
            totals.append(
                dict(
                    **head,
                    method=m,
                    **aggregate(values, FIELDS),
                    target=len(errors),
                    mae_um=round(1000 * np.mean(errors)) if errors else "",
                    raw_hits=sum(v["raw_hits"] for v in values),
                    post_hits=sum(v["post_hits"] for v in values),
                )
            )
        for a, b in (
            ("caption", "silent"),
            ("caption", "shift"),
            ("caption", "shuffled"),
            ("caption", "learned"),
            ("silent", "learned"),
        ):
            diff = np.array(
                [[r["scores"][a][k] - r["scores"][b][k] for k in metrics] for r in seq]
            )
            bounds = interval(
                diff / [1e6 if k.endswith("_ppm") else 1 for k in metrics]
            )
            repair = harm = paired = 0
            for r in seq:
                if not r["trace"]:
                    continue
                x, y = [r["trace"][m]["bad"] for m in (a, b)]
                if x is not None and y is not None:
                    paired += 1
                    repair += len(set(y) - set(x))
                    harm += len(set(x) - set(y))
            for k, col, (mean, lo, hi) in zip(metrics, diff.T, bounds, strict=True):
                moves.append(
                    dict(
                        **head,
                        method=a,
                        base=b,
                        metric=k,
                        higher=int(sum(col > 0)),
                        lower=int(sum(col < 0)),
                        tied=int(sum(col == 0)),
                        total=int(col.sum()),
                        mean_micro=int(mean),
                        lo_micro=int(lo),
                        hi_micro=int(hi),
                        paired=paired,
                        repaired=repair,
                        introduced=harm,
                    )
                )
    return {"scores.csv": totals, "moves.csv": moves}


def run(paired, refs, draw, graded, proposed, out, first, workers):
    torch.set_num_threads(1)
    roots = (draw, graded, proposed)
    meta = [read(d / "protocol.json") for d in roots]
    src = [read(d / "all/done.json") for d in roots]
    for d, m, s in zip(roots, meta, src, strict=True):
        if m["helpers"] != signature(m["helpers"]) or s["source"] != digest(
            d / "protocol.json"
        ):
            raise ValueError("Changed archive")
    if (
        not 1 <= workers <= 4
        or not out.resolve().is_relative_to(Path.home().resolve())
        or not meta[0]["paired"] == meta[2]["paired"] == digest(paired / "paired.json")
        or not meta[1]["source"] == meta[2]["source"] == digest(draw / "all/done.json")
        or meta[1]["refs"] != digest(refs)
    ):
        raise ValueError("Mixed studies")
    cases = cohort(paired, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "sources": [digest(d / "all/done.json") for d in roots],
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "intervene_contact_amount",
                    "draw_amount_text",
                    "summarize_visual_mates",
                    "draw_role_amount",
                    "grade_role_amount",
                    "draw_panel_vectors",
                    "train_panel_vectors",
                    "train_pair_readout",
                    "project_contact_tables",
                    "grade_contact_tables",
                    "score_stitch_program",
                    "run_free_boundary",
                    "free_boundary_lengths",
                    "free_pair_readout",
                    "intervene_signed_ratios",
                    "grade_stitch_vertex",
                    "grade_direct_control",
                    "draw_contact_continuations",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    inputs = {}
    jobs = []
    for i in range(SIZE + 1, 1 + (SIZE + 8 if first else 500)):
        name = f"case_{i:03d}.json"
        d, g, u = [
            checked(root, s["files"], i) for root, s in zip(roots, src, strict=True)
        ]
        inputs[name] = [s["files"][name] for s in src]
        if (
            not g["input"] == u["input"] == inputs[name][0]
            or not d["rank"] == u["rank"] == g["rank"] == i
            or g["design"] != cases[i - 1]["design_id"]
        ):
            raise ValueError("Changed design")
        if not first and i <= SIZE + 8:
            checked(out, pilot["files"], i)
        else:
            jobs.append((d, g, u, cases[i - 1], stamp, inputs[name]))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for v in pool.map(assess, jobs):
            record_json(out / f"case_{v['rank']:03d}.json", json.loads(compact(v)))
            if v["rank"] % 8 == 0:
                print(v["rank"], flush=True)
    files = {}
    rows = []
    for name, h in inputs.items():
        r = read(out / name)
        if r["source"] != stamp or r["inputs"] != h:
            raise ValueError("Different inputs")
        rows.append(r)
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "draw",
        "graded",
        "proposed",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
