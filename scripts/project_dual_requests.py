"""Keep the image program fixed while seeking compatibility with the training mode."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_joint_commands import ALL, interval
from grade_neutral_joint import geometry, program
from grade_stitch_vertex import as_trace
from grade_typed_links import SUPPORT
from guard_cut_geometry import failures
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from run_free_boundary import attempt, mapping_of
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from trace_command_transfer import LABELS, SOURCES

from sewable.gen.stitch_program import compact, expand

GATE = (
    "request_gate",
    "check_request_gate",
    "af87818870cc2d1ff5c2be4ebc6eee362cb56a4a6d31b36540a319526e021dd4",
)
TRIALS = ("duplicate", "dual")
METHODS = ("mode", "original", *TRIALS)
FIELDS = ("joint", "verified", "t2", "t1_fail", "iou_ppm", "f1_ppm", "fixed", "harmed")


def requested(own, alt, k):
    if k not in TRIALS:
        raise ValueError("Unknown arm")
    return [*own, *(alt if k == "dual" else own)]


def propose(d, flags):
    cache = {}
    out = {}
    for s in ALL:
        a, b = [d["runs"][s][k] for k in ("original", "mode")]
        if a == b or not all(flags[s]):
            out[s] = {}
            continue
        if (a, b) not in cache:
            x, y = [d["entries"][j] for j in (a, b)]
            if x["draft"] != y["draft"]:
                raise ValueError("Not paired")
            obj = d["drawings"][x["draft"]]["geometry"]
            p = parse_output(compact(obj), "geometry")[0]
            own, alt = [expand(obj, z["rules"]) for z in (x, y)]
            trials = {}
            for k in TRIALS:
                ops = requested(own, alt, k)
                sol = attempt(p, ops, True, False)
                status = sol["status"]
                if status == "ok":
                    q = restore(p, **sol["step"])
                    if any(residual(q, op) > 3 for op in ops):
                        status = "residual"
                    elif failures(q):
                        status = "cut"
                trials[k] = {"status": status, "solution": sol}
            cache[a, b] = trials
        out[s] = cache[a, b]
    return out


def inspect(d, g, decisions, ref):
    runs = {}
    cache = {}
    for s in ALL:
        original = g["scores"][s]["original"]
        scores = {k: g["scores"][s][k] for k in ("mode", "original")}
        j = d["runs"][s]["original"]
        for k in TRIALS:
            proposal = decisions[s].get(k)
            if not proposal or proposal["status"] != "ok":
                scores[k] = original
                continue
            token = j, compact(proposal["solution"])
            if token not in cache:
                e = d["entries"][j]
                i = e["draft"]
                obj = d["drawings"][i]["geometry"]
                p = parse_output(compact(obj), "geometry")[0]
                tr = as_trace(g["proofs"][i]["initial"])
                ctx = mapping_of(p, ref, tr)
                z, q, proof = geometry(
                    p,
                    ctx,
                    tr,
                    g["scores"][s]["raw"],
                    failures(p),
                    proposal["solution"],
                    0,
                )
                a = program(
                    q,
                    z,
                    expand(obj, e["rules"]),
                    expected(*reference(ref)),
                    obj["stitches"],
                    tr,
                    0,
                )
                if (
                    not a["self_pass"]
                    or a["t1_fail"]
                    or a["full_rule"] != original["full_rule"]
                    or a["peak_um"] > 10000
                ):
                    raise ValueError("Unexpected change")
                cache[token] = {**a, "proof": proof}
            scores[k] = cache[token]
        runs[s] = {
            k: {f: v[f] for f in FIELDS}
            | ({"proof": v["proof"]} if "proof" in v else {})
            for k, v in scores.items()
        }
    return runs


def tables(rows, first):
    if first:
        return {}
    totals = []
    changes = []
    for sub, n in SUPPORT.items():
        group = [r for r in rows if sub == "all" or r[sub]]
        if len(group) != n:
            raise ValueError("Cohort")
        x = np.array(
            [
                [[[r["runs"][s][m][k] for k in FIELDS] for m in METHODS] for s in ALL]
                for r in group
            ]
        )
        for j, m in enumerate(METHODS):
            for t, s in enumerate(ALL):
                a = [r["saved"][s][m]["status"] for r in group if m in r["saved"][s]]
                if set(a) - {"ok", "residual", "cut", "solver_failed"}:
                    raise ValueError("Unknown status")
                totals.append(
                    {
                        "subset": sub,
                        "n": n,
                        "seed": s,
                        "arm": m,
                        "tried": len(a),
                        **{
                            k: a.count(k)
                            for k in ("ok", "residual", "cut", "solver_failed")
                        },
                        **dict(zip(FIELDS, x[:, t, j].sum(0).tolist(), strict=True)),
                    }
                )
        if sub != "all":
            continue
        for a, b in [(2, 1), (3, 1), (3, 2), (3, 0)]:
            d = x[:, :, a] - x[:, :, b]
            y = d.mean(1)
            ng, (l, h) = interval(y, [r["group"] for r in group])
            for i, k in enumerate(FIELDS):
                scale = 1 if i < 4 else 100
                prev = x[:, :, 0, i] - x[:, :, 1, i]
                now = x[:, :, a, i] - x[:, :, 1, i]
                changes.append(
                    {
                        "arm": METHODS[a],
                        "baseline": METHODS[b],
                        "metric": k,
                        "groups": ng,
                        "up": int((d[:, :, i] > 0).sum()),
                        "down": int((d[:, :, i] < 0).sum()),
                        "delta": round(float(100 * y[:, i].mean() / scale), 6),
                        "lo": round(float(l[i] / scale), 6),
                        "hi": round(float(h[i] / scale), 6),
                        "recover_vs_original": int(((prev > 0) & (now > 0)).sum()),
                        "lose_vs_original": int(((prev < 0) & (now < 0)).sum()),
                    }
                )
    return {"dualrequest_changes.csv": changes, "dualrequest_totals.csv": totals}


def run(root, paired, refs, first, published):
    private(root)
    out = root / "dual_request"
    sources = (*SOURCES[2:], GATE)
    idx = []
    for k, script, h in sources:
        meta, f = inputs(root / k, "all", script)
        if (
            digest(root / k / "all/done.json") != h
            or "paired" in meta
            and meta["paired"] != digest(paired / "paired.json")
            or "refs" in meta
            and meta["refs"] != digest(refs)
        ):
            raise ValueError("Different archives")
        idx.append(f)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "check_request_gate",
                "trace_command_transfer",
                "grade_joint_commands",
                "marginal_draw",
                "repeat_typed_grade",
                "grade_typed_links",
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
                "grade_neutral_joint",
                "score_rule_recovery",
            )
        ),
        "sources": [h for _, _, h in sources],
        "plan": digest(Path("docs/dual-request-projection.md")),
    }
    ranks = list(PILOT if first else range(1, 501))
    saved = {}
    for i in ranks:
        d = checked(root / sources[0][0], idx[0], i)
        gate = checked(root / GATE[0], idx[2], i)
        if gate["input"][:2] != [f[f"case_{i:03d}.json"] for f in idx[:2]]:
            raise ValueError("Wrong readiness")
        flags = {
            s: [gate["runs"][s]["candidates"][k]["ready"] for k in ("original", "mode")]
            for s in ALL
        }
        saved[i] = json.loads(compact(propose(d, flags)))
    truth = cohort(paired, refs)
    rows = []
    for i in ranks:
        keys = [f[f"case_{i:03d}.json"] for f in idx]
        d, g = [
            checked(root / k, f, i)
            for (k, _, _), f in zip(sources[:2], idx[:2], strict=True)
        ]
        if g["input"][0] != keys[0]:
            raise ValueError("Unpaired")
        runs = inspect(d, g, saved[i], truth[i - 1])
        rows.append(
            json.loads(
                compact(
                    {
                        "rank": i,
                        "input": keys,
                        **{k: g[k] for k in LABELS},
                        "runs": runs,
                        "saved": saved[i],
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
