"""Compare mixtures on archived predictions and independently recovered programs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_garment_modes import BASE, NEW, choices, components
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RULES, evaluate
from guard_cut_geometry import failures
from intervene_contact_amount import pattern
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval
from train_garment_modes import FITS, N
from verify_order_replays import matched, transitions

from sewable.gen.stitch_program import compact

ARMS = (*BASE, *NEW)
PAIRS = (
    ("shared", "independent"),
    ("shared", "learned"),
    ("shared", "equal"),
    ("shared", "table"),
    ("shared", "shared_marginal"),
    ("shared", "independent_mode"),
    ("shared_marginal", "independent"),
    ("independent", "learned"),
)
METRICS = (
    "verified",
    "exact_verified",
    "complete",
    "t2",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)


def unique_score(d, step, ops):
    if step["status"] != "ok":
        return {"clean": 0, "bad": len(ops), "directed": 0}
    q = restore(pattern(d), **step["step"])
    bad = sum(residual(q, t) > 3 for t in ops)
    return {
        "clean": int(not bad and not failures(q)),
        "bad": bad,
        "directed": int(not bad),
    }


def assess(job):
    d, g, u, b, ref, source, hashes = job
    e = d["entry"]
    if e["status"] != u["status"]:
        raise ValueError("Different status")
    distinct = b["signed"] and b["gathers"] == "other" and not b["ambiguous"]
    r = {
        "rank": d["rank"],
        "design": g["design"],
        "source": source,
        "inputs": hashes,
        "unique": int(distinct),
        "support": g["support"],
        "gathers": g["gathers"],
        "signed": g["signed"],
    }
    scores = {m: g["scores"][m] for m in BASE}
    states = {}
    proofs = {}
    gates = {}
    fixed = {}
    if e["status"] != "ok":
        if distinct or not scores["learned"]["generation_rejected"]:
            raise ValueError("Lost plan")
        scores.update(dict.fromkeys(NEW, scores["learned"]))
        states = {m: {} for m in ARMS}
    else:
        gt = structure(json.loads(ref["geometry_text"]))
        target = contour_key(*gt)
        truth = reference(ref)
        variants = {}
        for m in BASE:
            key = e["owners"][m]
            draft = e["drafts"][key]
            step = e["steps"][key]
            states[m] = matched(draft, step, g["proof"][key]["initial"], scores[m])
            variants[m] = draft, step
        rules = choices(u["pred"])
        for name, z in u["entries"].items():
            variants[name] = z["draft"], z["step"]
        for m in NEW:
            key = u["owners"][m]
            if key not in scores:
                draft, step = variants[key]
                v, tr = evaluate(
                    ref,
                    target,
                    truth,
                    {"drawing": draft, "solutions": dict.fromkeys(RULES, step)},
                    g["signed"],
                )
                scores[key] = v[RULES[0]]
                proofs[key] = {"initial": tr["initial"], "post": tr[RULES[0]]}
                states[key] = matched(draft, step, tr["initial"], scores[key])
            scores[m] = scores[key]
            states[m] = states[key]
        for m in FITS:
            z = u["pred"][m]
            if (
                z["chosen"] != int(np.argmax(z["prior"]))
                or abs(sum(z["prior"]) - 1) > 1e-5
            ):
                raise ValueError("Gate drift")
            gates[m] = {
                "chosen": z["chosen"],
                "confidence": max(z["prior"]),
                "diversity": len({compact(t) for t in z["components"]}),
                "changed": int(z["marginal"] != z["components"][z["chosen"]]),
            }
        for m, plan in rules.items():
            key = u["owners"][m]
            if plan != (e["rules"][key] if key in BASE else rules[key]):
                raise ValueError("Alias drift")
        if distinct:
            cache = {}
            for m in (*ARMS, *components("shared"), *components("independent")):
                key = u["owners"].get(m, m)
                if key not in cache:
                    cache[key] = unique_score(*variants[key], b["ops"])
                fixed[m] = cache[key]
    moves = {a + "_" + c: transitions(states[a], states[c]) for a, c in PAIRS}
    return dict(**r, scores=scores, proof=proofs, gates=gates, fixed=fixed, moves=moves)


def groups(rows):
    yield "all", rows
    for tag in ("seen", "unseen", "none", "modal", "other"):
        yield tag, [r for r in rows if tag in (r["support"], r["gathers"])]
    yield "exact", [r for r in rows if r["signed"]]
    yield "invariant", [r for r in rows if r["unique"]]


def tables(rows):
    totals = []
    gates = []
    paired = []
    moves = []
    for tag, seq in groups(rows):
        if not seq:
            continue
        base = {"support": tag, "n": len(seq)}
        for m in ARMS:
            v = aggregate([r["scores"][m] for r in seq], FIELDS)
            totals.append(dict(**base, method=m, **v))
        valid = [r for r in seq if r["gates"]]
        if valid:
            for m in FITS:
                g = [r["gates"][m] for r in valid]
                gates.append(
                    dict(
                        **base,
                        method=m,
                        plans=len(g),
                        confidence_ppm=round(
                            1e6 * np.mean([v["confidence"] for v in g])
                        ),
                        changed=sum(v["changed"] for v in g),
                        distinct=sum(v["diversity"] for v in g),
                        multi=sum(v["diversity"] > 1 for v in g),
                        **{
                            f"chosen_{i}": sum(v["chosen"] == i for v in g)
                            for i in range(N)
                        },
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
            mv = [r["moves"][a + "_" + c] for r in seq]
            moves.append(
                dict(
                    **base,
                    method=a,
                    control=c,
                    **{k: sum(x[k] for x in mv) for k in mv[0]},
                )
            )
    fixed = []
    special = [r["fixed"] for r in rows if r["unique"]]
    if special:
        for m in (
            *ARMS,
            *components("shared"),
            *components("independent"),
            "best_shared",
            "best_independent",
        ):
            names = components(m[5:]) if m.startswith("best_") else [m]
            fixed.append(
                dict(
                    support="invariant",
                    n=len(special),
                    method=m,
                    **{
                        k: sum(
                            (min if k == "bad" else max)(v[t][k] for t in names)
                            for v in special
                        )
                        for k in ("clean", "directed", "bad")
                    },
                )
            )
    result = {
        "scores.csv": totals,
        "gates.csv": gates,
        "paired.csv": paired,
        "moves.csv": moves,
    }
    if fixed:
        result["invariant.csv"] = fixed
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
                    "draw_garment_modes",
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
