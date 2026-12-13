"""Score blind beam projections, then diagnose matched reference substitution."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from action_lookup import METHODS
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from free_pair_readout import project
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RULES, evaluate
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact

ALL = ("post", "fixed", *METHODS, "declared")
REASONS = ("rejected", "incomplete", "residual", "cut", "rematch", "t2_failure", "pass")
KINDS = ("seam_equal", "ease", "modal", "other_gather")


def reason(v):
    for field, label in zip(
        ("valid", "complete", "directed", "cut_directed", "stable_cut", "verified"),
        REASONS,
        strict=False,
    ):
        if not v[field]:
            return label
    return "pass"


def kind(op):
    if op[0] == "gather":
        return "modal" if abs(op[3] - 1.1) <= 1e-6 else "other_gather"
    if op[0] not in KINDS[:2]:
        raise ValueError("Unknown rule")
    return op[0]


def substitute(pred, truth):
    mapping = {pair(*op[1:3]): op for op in truth}
    keys = [pair(*op[1:3]) for op in pred]
    if (
        len(mapping) != len(truth)
        or len(set(keys)) != len(keys)
        or not mapping.keys() <= set(keys)
    ):
        raise ValueError("Inconsistent addresses")
    return [mapping.get(k, t) for k, t in zip(keys, pred, strict=True)]


def assess(job):
    i, stamp, group, ref, e, old, blind, inputs = job
    result = {
        "rank": i,
        "source": stamp,
        "group": group,
        "design": ref["design_id"],
        "inputs": inputs,
    }
    scores = {m: old["scores"]["beam"][m] for m in ("post", "fixed")}
    if e["status"] == "empty":
        if (
            blind["status"] != "empty"
            or scores["post"]["generation_rejected"] != 1
            or scores["post"] != scores["fixed"]
        ):
            raise ValueError("Missing rejection")
        return {
            **result,
            "scores": dict.fromkeys(ALL, scores["post"]),
            "bad": {k: [] for k in ALL},
            "kinds": [],
            "radius": "na",
        }
    d = e["drafts"]["free"]
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    original = old["proofs"]["beam"]["free"]["correspondence"]
    ops = original["ops"]
    declared = substitute(blind["ops"]["fixed"], ops)
    diagnostic = project({"declared": declared}, p)["declared"]
    steps = {
        **blind["steps"],
        "declared": diagnostic,
        **{m: e["steps"][m] for m in scores},
    }
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    exact = int(contour_key(*structure(d["geometry"])) == target)
    truth = reference(ref)
    cache = {}
    for m, value in scores.items():
        cache[compact(steps[m])] = (
            value,
            old["proofs"]["beam"]["free"]["after"][m],
        )
    novel = {compact(s): s for s in steps.values() if compact(s) not in cache}
    values = list(novel.values())
    for j in range(0, len(values), len(RULES)):
        group_steps = values[j : j + len(RULES)]
        solutions = dict.fromkeys(RULES, group_steps[0])
        solutions.update(zip(RULES, group_steps, strict=False))
        v, tr = evaluate(
            ref, target, truth, {"drawing": d, "solutions": solutions}, exact
        )
        if json.loads(compact(tr["initial"])) != original:
            raise ValueError("Correspondence drift")
        for k in RULES:
            cache[compact(solutions[k])] = (v[k], tr[k])
    bad = {}
    proof = {}
    for m in ALL:
        ev = steps[m]
        scores[m], proof[m] = cache[compact(ev)]
        if not scores[m]["valid"]:
            bad[m] = None
            continue
        q = restore(p, **ev["step"])
        bad[m] = [j for j, t in enumerate(ops) if residual(q, t) > 3]
        if len(bad[m]) != scores[m]["over"] or len(ops) != scores[m]["matched"]:
            raise ValueError("Residual accounting drift")
    radius = "na"
    mm = None
    if reason(scores["declared"]) == "residual":
        if len(ops) != len(declared):
            raise ValueError("Incomplete oracle")
        solution = optimize(p, declared, turn=True, hard=True)
        if solution is None:
            radius = "infeasible"
        else:
            mm = solution["radius"]
            radius = "outside" if mm > 10.00001 else "inside"
    return {
        **result,
        "scores": scores,
        "proof": proof,
        "declared": declared,
        "diagnostic": diagnostic,
        "bad": bad,
        "kinds": [kind(t) for t in ops],
        "radius": radius,
        "minimum_mm": mm,
    }


def changed(row, m, k):
    return row["scores"][m]["verified"] and not row["scores"][k]["verified"]


def subsets(rows):
    yield "all", rows
    for g in ("seen", "unseen"):
        yield g, [r for r in rows if r["group"] == g]
    complete = [r for r in rows if r["scores"]["post"]["complete"]]
    yield "complete", complete
    yield (
        "incomplete",
        [
            r
            for r in rows
            if r["scores"]["post"]["valid"] and not r["scores"]["post"]["complete"]
        ],
    )
    yield "gains", [r for r in rows if changed(r, "fixed", "post")]
    yield "with_other", [r for r in complete if "other_gather" in r["kinds"]]
    yield (
        "with_modal_only",
        [
            r
            for r in complete
            if "modal" in r["kinds"] and "other_gather" not in r["kinds"]
        ],
    )
    yield (
        "without_gather",
        [r for r in complete if not set(KINDS[2:]).intersection(r["kinds"])],
    )


def tables(rows):
    table = []
    moves = []
    for g, subset in subsets(rows):
        if not subset:
            continue
        for m in ALL:
            seq = [r["scores"][m] for r in subset]
            counts = aggregate(seq, FIELDS)
            table.append(
                {
                    "support": g,
                    "method": m,
                    "n": len(seq),
                    **counts,
                    **{"first_" + k: sum(reason(v) == k for v in seq) for k in REASONS},
                    **{
                        "lp_" + k: sum(r["radius"] == k for r in subset)
                        if m == "declared"
                        else 0
                        for k in ("inside", "outside", "infeasible")
                    },
                    **{
                        "gain_" + k: sum(changed(r, m, k) for r in subset)
                        for k in ("post", "fixed", "backoff")
                    },
                    **{
                        "loss_" + k: sum(changed(r, k, m) for r in subset)
                        for k in ("post", "fixed", "backoff")
                    },
                }
            )
        for a, b in (
            ("fixed", "post"),
            ("backoff", "post"),
            ("fixed", "backoff"),
            ("declared", "fixed"),
            ("declared", "backoff"),
        ):
            for label in KINDS:
                states = []
                missing = 0
                for r in subset:
                    for j, k in enumerate(r["kinds"]):
                        if label != k:
                            continue
                        if any(r["bad"][m] is None for m in (a, b)):
                            missing += 1
                        else:
                            states.append((j in r["bad"][a], j in r["bad"][b]))
                moves.append(
                    {
                        "support": g,
                        "method": a,
                        "base": b,
                        "kind": label,
                        "matched": len(states) + missing,
                        "missing": missing,
                        "repaired": states.count((False, True)),
                        "introduced": states.count((True, False)),
                        "both_bad": states.count((True, True)),
                        "both_ok": states.count((False, False)),
                    }
                )
    return {"scores.csv": table, "moves.csv": moves}


def run(paired, refs, draw, prior, ranking, proj, out, first, workers):
    if not out.resolve().is_relative_to(Path.home().resolve()) or not 1 <= workers <= 4:
        raise ValueError("Invalid output or worker limit")
    roots = (draw, prior, ranking, proj)
    meta = [read(d / "protocol.json") for d in roots]
    src = [read(d / "all/done.json") for d in roots]
    for d, m, s in zip(roots, meta, src, strict=True):
        if digest(d / "protocol.json") != s["source"] or m["helpers"] != signature(
            m["helpers"]
        ):
            raise ValueError("Archive drift")
    if not (
        meta[0]["paired"] == meta[3]["paired"] == digest(paired / "paired.json")
        and meta[1]["refs"] == digest(refs)
        and meta[1]["source"] == src[0]["source"]
        and meta[3]["source"] == digest(draw / "all/done.json")
    ):
        raise ValueError("Mixed studies")
    cases = cohort(paired, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "archives": [digest(d / "all/done.json") for d in roots],
            "helpers": signature(
                (
                    "free_boundary_lengths",
                    "grade_port_stream",
                    "run_free_boundary",
                    "free_pair_readout",
                    "score_coupled_images",
                    "score_stitch_vertex",
                    "score_stitch_program",
                    "shared_lengths",
                    "minimum_seam_radius",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Different pilot")
    jobs = []
    inputs = {}
    for i in range(1, 1 + (8 if first else SIZE)):
        name = f"case_{i:03d}.json"
        f = f"internal_{i:03d}.json"
        ref = cases[i - 1]
        a, b, c = [checked(roots[j], src[j]["files"], i) for j in (0, 1, 3)]
        inputs[name] = [s["files"][f if j == 2 else name] for j, s in enumerate(src)]
        r = read(ranking / f)
        if not (
            r["rank"] == i
            and r["input"] == "internal"
            and r["source"] == src[2]["source"]
            and digest(ranking / f) == inputs[name][2]
            and r["group"] in ("seen", "unseen")
            and b["input"] == c["input"] == inputs[name][0]
            and b["design"] == ref["design_id"]
        ):
            raise ValueError("Input drift")
        if not first and i <= 8:
            checked(out, pilot["files"], i)
        else:
            jobs.append(
                (i, stamp, r["group"], ref, a["entries"]["beam"], b, c, inputs[name])
            )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, row in enumerate(pool.map(assess, jobs), 1):
            record_json(out / f"case_{row['rank']:03d}.json", json.loads(compact(row)))
            if j % 4 == 0:
                print("graded", j, flush=True)
    rows = []
    saved = {}
    for name, hashes in inputs.items():
        r = read(out / name)
        if r["inputs"] != hashes or r["source"] != stamp:
            raise ValueError("Changed projection")
        rows.append(r)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "prior", "ranking", "proj", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
