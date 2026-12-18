"""Factorial reference interventions on a generated drawing, for diagnosis only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path

from audit_gather_chords import evaluate
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from paired_controls import references
from paired_program_peers import DRAW, archive
from predict_stitch_program import digest
from score_rule_recovery import expected, score
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from select_by_draft import predictions
from select_paired_redraft import CANDIDATES
from solve_chord_cones import solve
from trace_paired_policy_disagreement import LOOK, operations

from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

PLAN = Path("docs/chord-rule-exchange.md")
DIAG = "057599366195b75e335694791d053b096f67113cb7d9d75dc231f675344affac"
PRED = "631c89603602439ef00ff56c2747f92f20c82b34bd90274186854ec0c16561d4"
MODES = (
    "base",
    "T",
    "D",
    "TD",
    "V",
    "TV",
    "DV",
    "TDV",
    "TD+ease",
    "TD+modal",
    "TD+nonmodal",
)


def substitute(x, y, mode):
    if pair(*x[1:3]) != pair(*y[1:3]):
        raise ValueError("Shifted operation")
    mask, _, value = mode.partition("+")
    if x[0] != y[0]:
        return y if "T" in mask else x
    if x[0] == "seam_equal":
        return y
    field = (
        "ease" if x[0] == "ease" else "nonmodal" if abs(y[3] - 1.1) > 1e-6 else "modal"
    )
    return [
        x[0],
        *(y if "D" in mask else x)[1:3],
        y[3] if "V" in mask or field == value else x[3],
    ]


def trace(text, arm, item, prior, truth, initial):
    p, emitted, _ = parse_output(text, arm)
    grade, transfer = intent_transfer(p, *truth)
    oracle = matched_ops(grade)
    if (
        transfer["per_stitch"] != initial
        or transfer["n_declared"]
        or not 0 < len(oracle) == len(p.stitches) == len(truth[0].stitches)
    ):
        raise ValueError("Unmatched initial drawing")
    labels = expected(*truth)
    stitches = json.loads(text)["stitches"]
    names = {}
    solutions = {}
    seen = {}
    for k, (a, m) in CANDIDATES.items():
        if arm != a:
            continue
        pred = operations(item, m)
        if m == "emitted" and compact(pred) != compact(emitted):
            raise ValueError("Changed predictions")
        for mode in MODES:
            acts = [substitute(x, y, mode) for x, y in zip(pred, oracle, strict=True)]
            token = compact(acts)
            name = k + "_" + mode
            names[name] = seen.get(token, name)
            if token in seen:
                continue
            seen[token] = name
            acc = score(labels, stitches, acts, initial)["all"]
            q, status, d, path = solve(p, acts)
            row = {
                "status": status,
                "peak": d,
                "path": path,
                "ops": acts,
                "full_rule": acc["full_rule"],
                "correct": acc["three"],
            }
            if q is not None:
                result, post = evaluate(q, truth, grade, initial, oracle)
                row.update(
                    score=result,
                    post=post,
                    vertices={j: v.vertices.tolist() for j, v in q.panels.items()},
                )
            solutions[name] = row
        proof = solutions[names[k + "_TDV"]]
        if (
            not proof["full_rule"]
            or compact(proof["ops"]) != compact(oracle)
            or proof["status"] != prior["status"]
            or proof.get("vertices") != prior.get("vertices")
            or proof.get("score") != prior.get("new")
        ):
            raise ValueError("Intervention failed to restore declarations")
    return {"names": names, "solutions": solutions}


def one(task):
    i, sig, paths, texts, ref = task
    name = f"case_{i:03d}.json"
    b, verified, d, l = [
        checked(path, {name: h}, i) for path, h in zip(paths, sig, strict=True)
    ]
    if (
        b["input"][0] != sig[3]
        or verified["input"][1:3] != sig[2:]
        or l["input"] != sig[2]
        or bool(b["arms"]) != bool(verified["nonmodal"])
    ):
        raise ValueError("Source mismatch")
    records = {}
    for arm, prior in b["arms"].items():
        if prior["complete"]:
            records[arm] = trace(
                texts[arm],
                arm,
                d["drawings"][arm],
                prior,
                reference(ref),
                l["proof"][arm]["initial"],
            )
    return {"input": sig, "nonmodal": verified["nonmodal"], "records": records}


def summarize(data, k, mode, cap):
    rows = [d["solutions"][d["names"][k + "_" + mode]] for d in data]
    inside = [v for v in rows if v["peak"] is not None and v["peak"] <= cap + 1e-7]
    return {
        "arm": k,
        "cap": cap,
        "mask": mode,
        "n": len(rows),
        "none": sum(v["peak"] is None for v in rows),
        "over": sum(v["peak"] is not None and v["peak"] > cap + 1e-7 for v in rows),
        "witness": len(inside),
        "full_rule": sum(v["full_rule"] for v in rows),
        "correct": sum(v["correct"] for v in rows),
        **{
            m: sum(v["score"][m] for v in inside)
            for m in ("directed", "t2", "t1_fail", "stable", "verified")
        },
        "joint": sum(v["score"]["verified"] * v["full_rule"] for v in inside),
    }


def contribution(v):
    credit = dict.fromkeys("TDV", 0)
    for order in permutations("TDV"):
        mask = "base"
        for field in order:
            nxt = "".join(x for x in "TDV" if x in mask or x == field)
            credit[field] += v[nxt] - v[mask]
            mask = nxt
    if sum(credit.values()) != 6 * (v["TDV"] - v["base"]):
        raise ValueError("Incomplete attribution")
    return credit


def tables(rows):
    if (
        len(rows) != 500
        or sum(r["nonmodal"] for r in rows) != 303
        or sum(bool(r["records"]) for r in rows) != 52
    ):
        raise ValueError("Unexpected support")
    scores = []
    pairs = []
    for k, (arm, _) in CANDIDATES.items():
        data = [r["records"][arm] for r in rows if arm in r["records"]]
        for cap in (10, 20):
            part = [summarize(data, k, m, cap) for m in MODES]
            scores.extend(part)
            v = {s["mask"]: s["verified"] for s in part}
            if (
                v["TDV"]
                != {
                    ("geometry", 10): 19,
                    ("geometry", 20): 28,
                    ("program", 10): 12,
                    ("program", 20): 26,
                }[arm, cap]
            ):
                raise ValueError("Declared score changed")
            credit = contribution(v)
            delta = v["TD+nonmodal"] - v["TD"]
            missing = v["TDV"] - v["TD"]
            pairs.append(
                {
                    "arm": k,
                    "cap": cap,
                    **credit,
                    "remaining": missing,
                    "nonmodal": delta,
                    "prioritize_amount": int(
                        credit["V"] > max(0, credit["D"], credit["T"])
                        and delta > 0
                        and 2 * delta >= missing
                    ),
                }
            )
    return {"chord_exchange_scores.csv": scores, "chord_exchange_credit.csv": pairs}


def run(val, refs, draw, lookup, root, first, published):
    data, texts = predictions(val)
    sources = [
        (root / "gather_chords", "audit_gather_chords", DIAG),
        (root / "chord_assessment", "grade_chord_reach", PRED),
        (draw, "project_stitch_addresses", DRAW),
        (lookup, "grade_stitch_addresses", LOOK),
    ]
    files = []
    for path, code, h in sources:
        if digest(path / "all/done.json") != h:
            raise ValueError("Study changed")
        meta, idx = inputs(path, "all", code)
        if "refs" in meta and meta["refs"] != digest(refs):
            raise ValueError("Reference drift")
        files.append(idx)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "sources": [h for _, _, h in sources],
        "refs": digest(refs),
        "helpers": signature(
            (
                "audit_gather_chords",
                "solve_chord_cones",
                "compare_vertex_transfer",
                "compare_visible_repairs",
                "draw_port_stream",
                "paired_controls",
                "paired_program_peers",
                "predict_stitch_program",
                "score_rule_recovery",
                "score_stitch_program",
                "select_by_draft",
                "select_paired_redraft",
                "trace_paired_policy_disagreement",
                "check_plan_evidence",
            )
        ),
    }
    out = root / "chord_exchange"
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if old != stamp or any(
            r["input"] != [f[f"case_{i:03d}.json"] for f in files]
            for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Different inputs")
        if any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in tables(rows).items()
        ):
            raise ValueError("Changed summary")
        print("Verified exchange outcomes and marginal credits")
        return
    cases = data["cases"][:8] if first else data["cases"]
    targets = references(cases, "val", refs)
    tasks = []
    for i, c in enumerate(cases, 1):
        sig = [f[f"case_{i:03d}.json"] for f in files]
        tasks.append(
            (
                i,
                sig,
                [x[0] for x in sources],
                {k: t[i - 1] for k, t in texts.items()},
                targets[c["garment_id"]],
            )
        )
    with ProcessPoolExecutor(max_workers=2) as pool:
        stream = pool.map(one, tasks)

        def evaluate(i, name):
            r = next(stream)
            if r["input"] != [f[name] for f in files]:
                raise ValueError("Order changed")
            return r

        rows = archive(out, stamp, first, evaluate, tables)
    print(
        "distinct program solves",
        sum(len(v["solutions"]) for r in rows for v in r["records"].values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
