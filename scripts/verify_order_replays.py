"""Verify contact-order selections with common-address comparisons across closure."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_order_replays import PICKS
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_contact_geometry import compare, grade
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RULES, evaluate
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact

NAMES = ("post", "fixed", "backoff", "equal", "separate", "early")
DRAFT = dict(
    zip(NAMES, ("free", "free", "free", "equal", "separate", "early"), strict=True)
)
PAIRS = (
    ("fixed", "post"),
    ("fixed", "backoff"),
    ("separate", "equal"),
    ("separate", "early"),
    ("separate", "fixed"),
    ("early", "backoff"),
    ("early", "equal"),
    ("equal", "post"),
)


def matched(d, ev, tr, v):
    if not v["valid"]:
        return {}
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    q = restore(p, **ev["step"])
    index = {pair(s.a, s.b): j for j, s in enumerate(p.stitches)}
    truth = {w["stitch"]: w for w in tr["correspondence"]}
    result = {}
    for op in tr["ops"]:
        j = index[pair(*op[1:3])]
        r = truth[j]
        if r["gt"] is None:
            raise ValueError("Missing reference")
        k = compact([op, r["gt"], r["gt_constraint"]])
        result[k] = int(residual(q, op) > 3)
    if len(result) != v["matched"] or sum(result.values()) != v["over"]:
        raise ValueError("Matched error count changed")
    return result


def transitions(a, b):
    k = a.keys() & b.keys()
    return {
        "same": len(k),
        "removed": len(b) - len(k),
        "added": len(a) - len(k),
        "repaired": sum(b[j] > a[j] for j in k),
        "introduced": sum(a[j] > b[j] for j in k),
        "bad_both": sum(a[j] * b[j] for j in k),
        "removed_bad": sum(b[j] for j in b.keys() - k),
        "added_bad": sum(a[j] for j in a.keys() - k),
    }


def verify(e, ref, prior=None):
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    truth = reference(ref)
    ok = e["status"] == "ok"
    exact = int(
        ok and contour_key(*structure(e["drafts"]["free"]["geometry"])) == target
    )
    if prior:
        old, tab = prior
        scores = old["scores"]["beam"].copy()
        proof = old["proofs"]["beam"].copy()
        scores["backoff"] = tab["scores"]["backoff"]
    else:
        scores, proof = grade(e, ref, target, truth, exact)
    if not ok:
        return dict.fromkeys(NAMES, scores["post"]), proof, {k: {} for k in NAMES}
    for m in ("backoff", "early"):
        if m in scores:
            continue
        d = e["drafts"][DRAFT[m]]
        alias = next(
            (
                a
                for a in scores
                if e["drafts"][DRAFT[a]] == d and e["steps"][a] == e["steps"][m]
            ),
            None,
        )
        if alias:
            scores[m] = scores[alias]
            proof[DRAFT[m]] = proof[DRAFT[alias]]
        else:
            solutions = dict.fromkeys(RULES, e["steps"][m])
            v, tr = evaluate(
                ref, target, truth, {"drawing": d, "solutions": solutions}, exact
            )
            scores[m] = v["equal"]
            if DRAFT[m] in proof and json.loads(compact(tr["initial"])) != json.loads(
                compact(proof[DRAFT[m]]["correspondence"])
            ):
                raise ValueError("Changed free mapping")
            if DRAFT[m] not in proof:
                proof[DRAFT[m]] = {
                    "correspondence": tr["initial"],
                    "unprojected": v["raw"],
                    "after": {},
                }
            proof[DRAFT[m]]["after"][m] = tr["equal"]
    states = {
        m: matched(
            e["drafts"][DRAFT[m]],
            e["steps"][m],
            proof[DRAFT[m]]["correspondence"],
            scores[m],
        )
        for m in NAMES
    }
    return scores, proof, states


def assess(job):
    i, stamp, inputs, ref, row, old, tab, rank = job
    result = {
        "source": stamp,
        "inputs": inputs,
        "design": ref["design_id"],
        "rank": i,
        "group": rank["group"],
        "scores": {},
        "proofs": {},
        "changes": {},
    }
    for m in PICKS:
        k = row["owners"][m]
        if k != m:
            result["scores"][m] = result["scores"][k]
            result["changes"][m] = result["changes"][k]
            continue
        scores, trace, states = verify(
            row["entries"][m], ref, (old, tab) if m == "mean" else None
        )
        result["scores"][m] = scores
        result["proofs"][m] = trace
        result["changes"][m] = {
            a + "_" + b: transitions(states[a], states[b]) for a, b in PAIRS
        }
    return result


def tables(rows):
    scores = []
    moves = []
    seams = []
    for tag in ("all", "seen", "unseen"):
        group = [r for r in rows if tag == "all" or r["group"] == tag]
        if not group:
            continue
        key = {"support": tag, "n": len(group)}
        series = {
            (m, k): [r["scores"][m][k] for r in group] for m in PICKS for k in NAMES
        }
        for (m, k), seq in series.items():
            scores.append({**key, "method": m, "rule": k, **aggregate(seq, FIELDS)})
            if m == "mixed":
                moves.extend(
                    compare(
                        seq,
                        series["mean", k],
                        {**key, "method": m, "rule": k, "base": "mean", "control": k},
                    )
                )
        for m in PICKS:
            for a, b in PAIRS:
                info = {**key, "method": m, "rule": a, "base": m, "control": b}
                moves.extend(compare(series[m, a], series[m, b], info))
                seq = [r["changes"][m][a + "_" + b] for r in group]
                seams.append({**info, **{k: sum(r[k] for r in seq) for k in seq[0]}})
    return {"scores.csv": scores, "moves.csv": moves, "seams.csv": seams}


def run(paired, refs, draw, prior, lookup, ranking, out, first, workers):
    roots = (draw, prior, lookup, ranking)
    src = [read(d / "all/done.json") for d in roots]
    archives = [digest(d / "all/done.json") for d in roots]
    meta = [read(d / "protocol.json") for d in roots]
    for d, s, m in zip(roots, src, meta, strict=True):
        if s["source"] != digest(d / "protocol.json") or m["helpers"] != signature(
            m["helpers"]
        ):
            raise ValueError("Changed inputs")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and 1 <= workers <= 4
        and meta[0]["paired"] == digest(paired / "paired.json")
        and meta[1]["refs"] == digest(refs)
        and meta[2]["archives"][1] == archives[1]
        and meta[3]["inputs"][-1] == meta[0]["archives"][-1]
    ):
        raise ValueError("Mixed cohort")
    cases = cohort(paired, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": archives,
            "helpers": signature(
                (
                    "draw_order_replays",
                    "grade_order_replays",
                    "grade_contact_geometry",
                    "grade_port_stream",
                    "score_stitch_vertex",
                    "score_stitch_program",
                    "score_coupled_images",
                    "run_free_boundary",
                    "grade_direct_control",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot changed")
    inputs = {}
    jobs = []
    for i in range(1, 1 + (8 if first else SIZE)):
        name = f"case_{i:03d}.json"
        ref = cases[i - 1]
        row, old, tab, rank = [
            checked(d, s["files"], i) for d, s in zip(roots, src, strict=True)
        ]
        inputs[name] = [s["files"][name] for s in src]
        if not (
            old["design"] == tab["design"] == ref["design_id"]
            and old["input"] == row["original"] == tab["inputs"][0]
            and row["input"] == rank["input"]
        ):
            raise ValueError("Unpaired design")
        if not first and i <= 8:
            checked(out, pilot["files"], i)
        else:
            jobs.append((i, stamp, inputs[name], ref, row, old, tab, rank))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for count, v in enumerate(pool.map(assess, jobs), 1):
            record_json(out / f"case_{v['rank']:03d}.json", json.loads(compact(v)))
            if count % 4 == 0:
                print(count, flush=True)
    rows = []
    files = {}
    for name, hashes in inputs.items():
        r = read(out / name)
        if r["inputs"] != hashes or r["source"] != stamp:
            raise ValueError("Input drift")
        rows.append(r)
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "prior", "lookup", "ranking", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
