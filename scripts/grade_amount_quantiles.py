"""Measure fixed-role quantile coverage through closure, projection and independent rematching."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_amount_quantiles import LISTS, permutation, select
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_contact_tables import kind
from grade_direct_control import aggregate
from grade_garment_modes import METRICS, groups, unique_score
from grade_port_stream import FIELDS, RULES, evaluate
from intervene_contact_amount import pattern
from intervene_signed_ratios import movement
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

BASE = "learned"
SLOTS = tuple(dict.fromkeys(m for names in LISTS.values() for m in names))
ARMS = (*SLOTS, *LISTS)
PAIRS = (("aligned", BASE), ("shuffled", BASE), ("aligned", "shuffled"))
STAGES = ("request", "closed", "projected")


def check_menu(e, u):
    rules = u["rules"]
    if rules[BASE] != e["rules"][BASE]:
        raise ValueError("Different median")
    for j, c in enumerate(rules[BASE]):
        x = [rules[k][j] for k in LISTS["aligned"][1:]]
        y = [rules[k][j] for k in LISTS["shuffled"][1:]]
        if [x[k] for k in permutation(u["rank"], j)] != y:
            raise ValueError("Changed marginals")
        if any((v and v[:2]) != (c and c[:2]) for v in x):
            raise ValueError("Changed roles")
    f = e["drafts"]["free"]
    p = pattern(f)
    lengths = [
        [p.edge(tuple(a)).length(), p.edge(tuple(b)).length()]
        for a, b, _ in f["geometry"]["stitches"]
    ]
    picks, costs = select(rules, lengths)
    if picks != u["picks"] or costs != u["costs"]:
        raise ValueError("Selector drift")
    if any(rules[u["owners"][m]] != rules[m] for m in SLOTS):
        raise ValueError("Different rule under alias")


def pinned(e, g, truth):
    t = g["proof"][e["owners"][BASE]]["initial"]
    ops = {pair(*op[1:3]): op for op in t["ops"]}
    gt, graph = truth
    addresses = []
    for c in t["correspondence"]:
        if c["gt"] is None:
            continue
        j = c["stitch"]
        a, b, _ = e["raw"]["geometry"]["stitches"][j]
        op = ops[pair(a, b)]
        if kind(op) != "other_gather":
            continue
        side = [a, b].index(op[1])
        donor = tuple(c["gt"][side])
        t0 = graph.seam_relation_for_stitch(*map(tuple, c["gt"]))
        if (
            t0.type != "gather"
            or tuple(t0.args["a"]) != donor
            or abs(t0.args["r"] - op[3]) > 1e-8
        ):
            raise ValueError("Changed donor")
        addresses.append((j, side, op, gt.edge(donor).length()))
    return addresses


def stages(addresses, codes, p, q):
    out = {k: [] for k in ("role", *STAGES)}
    for j, side, op, length in addresses:
        z = codes[j]
        ok = bool(z) and z[1] == side
        out["role"].append(int(ok))
        out["request"].append(int(ok and length * abs(1 / z[2] - 1 / op[3]) <= 3))
        for k, v in (("closed", p), ("projected", q)):
            out[k].append(int(v is not None and residual(v, op) <= 3))
    return out


def assess(job):
    d, g, u, b, ref, stamp, h = job
    e = d["entry"]
    if e["status"] != u["status"] or u["rank"] != d["rank"]:
        raise ValueError("Different plan")
    unique = b["signed"] and b["gathers"] == "other" and not b["ambiguous"]
    row = {
        "rank": d["rank"],
        "design": g["design"],
        "inputs": h,
        "source": stamp,
        "unique": int(unique),
        "support": g["support"],
        "gathers": g["gathers"],
        "signed": g["signed"],
    }
    if e["status"] != "ok":
        if unique or not g["scores"][BASE]["generation_rejected"]:
            raise ValueError("Lost plan")
        return dict(
            **row,
            scores=dict.fromkeys(ARMS, g["scores"][BASE]),
            fixed={},
            stages=dict.fromkeys(ARMS, stages([], [], None, None)),
            picks={},
            owners={},
            proof={},
        )
    check_menu(e, u)
    truth = reference(ref)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    addresses = pinned(e, g, truth)
    scores = {BASE: g["scores"][BASE]}
    key = e["owners"][BASE]
    variants = {
        BASE: {"draft": e["drafts"][key], "step": e["steps"][key]},
        **u["entries"],
    }
    proof = {}
    masks = {}
    fixed = {}
    owners = {**u["owners"], **{k: u["owners"][m] for k, m in u["picks"].items()}}
    for name, v in variants.items():
        draft, step = v["draft"], v["step"]
        if name != BASE:
            fresh, tr = evaluate(
                ref,
                target,
                truth,
                {"drawing": draft, "solutions": dict.fromkeys(RULES, step)},
                g["signed"],
            )
            scores[name] = fresh[RULES[0]]
            proof[name] = {"initial": tr["initial"], "post": tr[RULES[0]]}
        p = pattern(draft) if draft["status"] == "ok" else None
        q = restore(p, **step["step"]) if step["status"] == "ok" else None
        if q is not None and movement(p, q) > 10.00001:
            raise ValueError("Exceeded displacement constraint")
        masks[name] = stages(addresses, u["rules"][name], p, q)
        if unique:
            fixed[name] = unique_score(draft, step, b["ops"])
            fixed[name]["gather"] = [
                int(q is not None and residual(q, t) <= 3)
                for t in b["ops"]
                if kind(t) == "other_gather"
            ]

    def aliases(z):
        return {m: z[owners[m]] for m in ARMS}

    return dict(
        **row,
        scores=aliases(scores),
        stages=aliases(masks),
        fixed=aliases(fixed) if unique else {},
        owners=owners,
        picks=u["picks"],
        proof=proof,
    )


def best(matrix):
    n = len(matrix[0])
    if not n:
        return (0, 0, 0, 0)
    whole = max(map(sum, matrix))
    local = sum(map(max, zip(*matrix, strict=True)))
    return whole, local, int(whole == n), int(local == n)


def summarize(matrices):
    cols = zip(*map(best, matrices), strict=True)
    return dict(
        zip(
            ("whole", "local", "whole_complete", "local_complete"),
            map(sum, cols),
            strict=True,
        )
    )


def transitions(rows, m):
    seq = [r["stages"][m] for r in rows]
    out = {k: sum(sum(e[k]) for e in seq) for k in ("role", *STAGES)}
    out["seams"] = sum(len(e["role"]) for e in seq)
    out["designs"] = sum(bool(e["role"]) for e in seq)
    for a, b in itertools.pairwise(STAGES):
        delta = [y - x for e in seq for x, y in zip(e[a], e[b], strict=True)]
        out[b + "_gain"] = delta.count(1)
        out[b + "_loss"] = delta.count(-1)
    return out


def tables(rows):
    totals = []
    paired = []
    ceilings = []
    trace = []
    for tag, seq in groups(rows):
        if not seq:
            continue
        base = {"support": tag, "n": len(seq)}
        for m in ARMS:
            v = aggregate([r["scores"][m] for r in seq], FIELDS)
            totals.append(
                dict(
                    **base,
                    method=m,
                    **v,
                    switched=sum(r["owners"].get(m, BASE) != BASE for r in seq),
                )
            )
        for a, c in PAIRS:
            z = np.array(
                [[r["scores"][a][k] - r["scores"][c][k] for k in METRICS] for r in seq],
                dtype=float,
            )
            z[:, -2:] /= 1e6
            for k, col, limits in zip(METRICS, z.T, interval(z), strict=True):
                paired.append(effect(tag, a, c, k, col, limits))
        for group, names in LISTS.items():
            counts = {
                k: sum(max(r["scores"][m][k] for m in names) for r in seq)
                for k in ("verified", "t2", "strict", "exact_verified")
            }
            ceilings.append(
                dict(
                    **base,
                    method=group,
                    **counts,
                    distinct=sum(
                        len({r["owners"][m] for m in names}) for r in seq if r["owners"]
                    ),
                )
            )
    for m in ARMS:
        trace.append(dict(method=m, **transitions(rows, m)))
    limits = []
    special = [r for r in rows if r["unique"]]
    for group, names in [
        *((m, (m,)) for m in (BASE, *LISTS)),
        *[(m + "_list", s) for m, s in LISTS.items()],
    ]:
        for k in STAGES:
            matrices = [[r["stages"][m][k] for m in names] for r in rows]
            limits.append(
                dict(
                    method=group,
                    stage=k,
                    designs=sum(bool(v[0]) for v in matrices),
                    seams=sum(len(v[0]) for v in matrices),
                    **summarize(matrices),
                )
            )
        if special:
            matrices = [[r["fixed"][m]["gather"] for m in names] for r in special]
            limits.append(
                dict(
                    method=group,
                    stage="invariant_projected",
                    designs=len(special),
                    seams=sum(len(v[0]) for v in matrices),
                    **summarize(matrices),
                )
            )
    invariant = []
    if special:
        for group, names in [
            *((m, (m,)) for m in ARMS),
            *[(m + "_list", s) for m, s in LISTS.items()],
        ]:
            invariant.append(
                dict(
                    method=group,
                    n=len(special),
                    **{
                        k: sum(
                            (min if k == "bad" else max)(
                                r["fixed"][m][k] for m in names
                            )
                            for r in special
                        )
                        for k in ("clean", "directed", "bad")
                    },
                )
            )
    result = {
        "scores.csv": totals,
        "paired.csv": paired,
        "ceilings.csv": ceilings,
        "trace.csv": trace,
        "limits.csv": limits,
    }
    if invariant:
        result["invariant.csv"] = invariant
    return result


def run(paired, refs, draw, grade, pred, bounds, out, first, workers):
    torch.set_num_threads(1)
    roots = (draw, grade, pred, bounds)
    src = [read(d / "all/done.json") for d in roots]
    meta = [read(d / "protocol.json") for d in roots]
    hashes = [digest(d / "all/done.json") for d in roots]
    for d, m, s in zip(roots, meta, src, strict=True):
        if m["helpers"] != signature(m["helpers"]) or s["source"] != digest(
            d / "protocol.json"
        ):
            raise ValueError("Stale inputs")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not 1 <= workers <= 4
        or meta[0]["paired"] != digest(paired / "paired.json")
        or meta[1]["refs"] != digest(refs)
        or not meta[1]["source"] == meta[2]["source"] == hashes[0]
        or meta[3]["sources"][:2] != hashes[:2]
    ):
        raise ValueError("Different cohort")
    cases = cohort(paired, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "helpers": signature(
                (
                    "draw_amount_quantiles",
                    "grade_garment_modes",
                    "intervene_signed_ratios",
                    "intervene_contact_amount",
                    "grade_contact_tables",
                    "grade_port_stream",
                    "score_stitch_vertex",
                    "run_free_boundary",
                    "verify_order_replays",
                    "grade_direct_control",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "free_boundary_lengths",
                    "bound_contour_orbits",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    jobs = []
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d, g, u, b = [
            checked(root, s["files"], i) for root, s in zip(roots, src, strict=True)
        ]
        h = [s["files"][name] for s in src]
        if (
            not g["input"] == u["input"] == h[0]
            or not b["design"] == g["design"] == cases[i - 1]["design_id"]
            or g["signed"] != b["signed"]
        ):
            raise ValueError("Design drift")
        if not first and i <= 120:
            if checked(out, pilot["files"], i)["inputs"] != h:
                raise ValueError("Pilot drift")
            files[name] = pilot["files"][name]
        else:
            jobs.append((d, g, u, b, cases[i - 1], stamp, h))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for row in pool.map(assess, jobs):
            name = f"case_{row['rank']:03d}.json"
            record_json(out / name, json.loads(compact(row)))
            files[name] = digest(out / name)
            if row["rank"] % 8 == 0:
                print(row["rank"], flush=True)
    rows = [read(out / name) for name in files]
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "pred", "bounds", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
