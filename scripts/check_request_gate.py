"""Choose between generated programs using only their projected geometry and feasibility."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from audit_native_ease import evaluate
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from grade_joint_commands import ALL, interval
from grade_stitch_vertex import as_trace
from grade_typed_links import SUPPORT
from guard_cut_geometry import failures
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from run_free_boundary import mapping_of
from score_coupled_images import cohort
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_chord_cones import intervals, scaffold
from solve_local_seam_graph import residual
from trace_command_transfer import LABELS, SOURCES

from sewable.gen.stitch_program import compact, expand

TRANSFER = (
    "command_transfer",
    "trace_command_transfer",
    "6c800218dc9c3b6c0e8cc95e90d9edae173f8855437e7a75352b9eb807cb8d6b",
)
STATIC = ("original", "mode")
POLICIES = (*STATIC, "ready_original", "ready_mode", "hard_original", "hard_mode")
METRICS = (
    "cycle",
    "full_rule",
    "joint",
    "verified",
    "t2",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)


def radius(p, ops):
    step = optimize(p, ops, turn=True, hard=True)
    if step is None:
        return None
    q = restore(p, step)
    if any(residual(q, x) > 3.00001 for x in ops):
        raise ValueError("Invalid witness")
    return float(step["radius"])


def select(a, b, candidates):
    x, y = candidates[a], candidates[b]
    swap = not x["ready"] and y["ready"]
    hard = swap and x["built"] and (x["radius"] is None or x["radius"] > 10.00001)
    return {a: a, "ready_" + a: b if swap else a, "hard_" + a: b if hard else a}


def candidates(d):
    cache = {}
    prepared = {}
    choices = {}
    for s in ALL:
        ids = d["runs"][s]
        if d["entries"][ids["mode"]]["draft"] != d["entries"][ids["original"]]["draft"]:
            raise ValueError("Changed drafts")
        pair = {}
        for m in STATIC:
            j = ids[m]
            if j not in cache:
                e = d["entries"][j]
                draft = d["drawings"][e["draft"]]
                if draft["status"] != "ok" or e["solution"]["status"] != "ok":
                    cache[j] = {
                        "ready": 0,
                        "own": 0,
                        "cut": 0,
                        "radius": None,
                        "built": 0,
                    }
                else:
                    obj = draft["geometry"]
                    p = parse_output(compact(obj), "geometry")[0]
                    ops = expand(obj, e["rules"])
                    q = restore(p, **e["solution"]["step"])
                    own = int(bool(ops) and all(residual(q, x) <= 3 for x in ops))
                    cut = int(bool(failures(q)))
                    cache[j] = {
                        "ready": own * (1 - cut),
                        "own": own,
                        "cut": cut,
                        "built": 1,
                    }
                    prepared[j] = p, ops
            pair[m] = cache[j]
        for m, x in pair.items():
            if not x["ready"] and "radius" not in x:
                x["radius"] = radius(*prepared[ids[m]])
        choices[s] = select(*STATIC, pair) | select(*STATIC[::-1], pair)
    return cache, choices


def analyze(d, g, tr, ref, pool):
    cache, choices = pool
    runs = {}
    for s in ALL:
        v = tr["runs"][s]
        z = g["scores"][s]
        j = d["runs"][s]
        c = {m: cache[j[m]] for m in STATIC}
        for m, x in c.items():
            if (x["built"], x["own"], x["cut"]) != (
                z[m]["valid"],
                z[m]["self_pass"],
                z[m]["t1_fail"],
            ):
                raise ValueError("Replay mismatch")
        outcome = {
            m: {k: int(v[m]["cycle"] if k == "cycle" else z[m][k]) for k in METRICS}
            for m in STATIC
        }
        loss = None
        if z["mode"]["verified"] and not z["original"]["verified"]:
            loss = next(
                k
                for k in (
                    "valid",
                    "complete",
                    "directed",
                    "cut_directed",
                    "stable_cut",
                    "t2",
                )
                if not z["original"][k]
            )
        diag = None
        if (
            v["original"]["cycle"]
            and not v["mode"]["cycle"]
            and v["original"]["stage"] == "self_pass"
        ):
            idx = j["original"]
            entry = d["entries"][idx]
            obj = d["drawings"][entry["draft"]]["geometry"]
            p, ops = (
                parse_output(compact(obj), "geometry")[0],
                expand(obj, entry["rules"]),
            )
            trace = as_trace(g["proofs"][d["entries"][idx]["draft"]]["initial"])
            ctx = mapping_of(p, ref, trace)
            relaxed = bool(intervals(scaffold(p)[1], ops, 10))
            r = c["original"]["radius"]
            stats, meta = evaluate(p, ops, trace, ctx, True)
            diag = {
                "outside": int(r is None or r > 10.00001),
                "blocked": int(relaxed),
                "stats": stats,
                "proof": meta,
            }
            if relaxed and (not diag["outside"] or stats["built"]):
                raise ValueError("Contradictory interval")
        runs[s] = {
            "candidates": c,
            "policy": choices[s],
            "scores": outcome,
            "loss": loss,
            "diagnosis": diag,
        }
    return runs


def tables(rows, first):
    if first:
        return {}
    changes = []
    totals = []
    losses = Counter()
    diagnostics = []
    for sub, n in SUPPORT.items():
        group = [r for r in rows if sub == "all" or r[sub]]
        if len(group) != n:
            raise ValueError("Cohort")

        def values(e):
            return [[e["scores"][e["policy"][m]][k] for k in METRICS] for m in POLICIES]

        x = np.array([[values(r["runs"][s]) for s in ALL] for r in group])
        for t, s in enumerate(ALL):
            cases = [r["runs"][s] for r in group]
            for j, m in enumerate(POLICIES):
                switched = sum(e["policy"][m] != m.split("_")[-1] for e in cases)
                totals.append(
                    {
                        "subset": sub,
                        "n": n,
                        "seed": s,
                        "policy": m,
                        "switch": switched,
                        **dict(zip(METRICS, x[:, t, j].sum(0).tolist(), strict=True)),
                    }
                )
            if sub != "all":
                continue
            ds = []
            for e in cases:
                if e["loss"]:
                    a, b = [e["candidates"][m] for m in STATIC]
                    losses[
                        e["loss"],
                        a["ready"],
                        b["ready"],
                        int(e["policy"]["hard_original"] == "mode"),
                    ] += 1
                if e["diagnosis"]:
                    ds.append(e["diagnosis"])
            diagnostics.append(
                {
                    "seed": s,
                    "events": len(ds),
                    "outside": sum(d["outside"] for d in ds),
                    "blocked": sum(d["blocked"] for d in ds),
                    **{
                        k: sum(d["stats"][k] for d in ds)
                        for k in ("built", "clean", "directed", "t2", "verified")
                    },
                }
            )
        if sub != "all":
            continue
        for j, m in enumerate(POLICIES[2:], 2):
            for h, b in enumerate(STATIC):
                d = x[:, :, j] - x[:, :, h]
                y = d.mean(1)
                ng, (l, u) = interval(y, [r["group"] for r in group])
                for i, k in enumerate(METRICS):
                    scale = 100 if k.endswith("_ppm") else 1
                    changes.append(
                        {
                            "policy": m,
                            "baseline": b,
                            "metric": k,
                            "groups": ng,
                            "up": int((d[:, :, i] > 0).sum()),
                            "down": int((d[:, :, i] < 0).sum()),
                            "delta": round(float(y[:, i].mean() * 100 / scale), 5),
                            "lo": round(float(l[i] / scale), 5),
                            "hi": round(float(u[i] / scale), 5),
                        }
                    )
    return {
        "requestgate_effects.csv": changes,
        "requestgate_totals.csv": totals,
        "requestgate_failures.csv": [
            {
                "first": k,
                "original_ready": a,
                "mode_ready": b,
                "hard_swap": c,
                "events": v,
            }
            for (k, a, b, c), v in sorted(losses.items())
        ],
        "requestgate_rotation.csv": diagnostics,
    }


def run(root, paired, refs, first, published):
    import json

    private(root)
    out = root / "request_gate"
    idx = []
    sources = (*SOURCES[2:], TRANSFER)
    for k, script, h in sources:
        src = root / k
        meta, files = inputs(src, "all", script)
        if (
            digest(src / "all/done.json") != h
            or "paired" in meta
            and meta["paired"] != digest(paired / "paired.json")
            or "refs" in meta
            and meta["refs"] != digest(refs)
        ):
            raise ValueError("Changed archives")
        idx.append(files)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "trace_command_transfer",
                "grade_joint_commands",
                "marginal_draw",
                "repeat_typed_grade",
                "grade_typed_links",
                "audit_native_ease",
                "solve_chord_cones",
                "free_boundary_lengths",
                "guard_cut_geometry",
                "solve_local_seam_graph",
                "score_stitch_program",
                "score_coupled_images",
                "compare_vertex_transfer",
                "draw_port_stream",
                "run_free_boundary",
                "grade_stitch_vertex",
                "shared_lengths",
                "minimum_seam_radius",
                "close_program_balance",
                "bound_free_seams",
            )
        ),
        "sources": [h for _, _, h in sources],
        "plan": digest(Path("docs/command-feasibility.md")),
    }
    ranks = list(PILOT if first else range(1, 501))
    # Choose before loading grades or targets. Keep only the decisions for this pass.
    saved = {}
    for i in ranks:
        drawing = checked(root / "forest_patterns", idx[0], i)
        pool = candidates(drawing)
        saved[i] = pool
        if i % 100 == 0:
            print("selected", i, flush=True)
    truth = cohort(paired, refs)
    rows = []
    for i in ranks:
        keys = [f[f"case_{i:03d}.json"] for f in idx]
        d, g, tr = [
            checked(root / k, f, i) for (k, _, _), f in zip(sources, idx, strict=True)
        ]
        if (
            g["input"][0] != keys[0]
            or tr["input"][2:] != keys[:2]
            or any(tr[k] != g[k] for k in LABELS)
        ):
            raise ValueError("Unpaired")
        runs = analyze(d, g, tr, truth[i - 1], saved[i])
        rows.append(
            json.loads(
                compact(
                    {
                        "rank": i,
                        "input": keys,
                        **{k: tr[k] for k in LABELS},
                        "runs": runs,
                    }
                )
            )
        )
    part = "first" if first else "all"
    t = tables(rows, first)
    if not published:
        seal(out, stamp, rows, first, t)
    info, files = inputs(out, part, Path(__file__).stem)
    if info != stamp:
        raise ValueError("Changed protocol")
    for r in rows:
        if checked(out, files, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed case")
    for name, data in t.items():
        f = out / part / name
        if (
            render(data) != f.read_bytes()
            or published
            and render(data) != (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Table drift")
        print(name, digest(f))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("paired", type=Path)
    p.add_argument("refs", type=Path)
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
