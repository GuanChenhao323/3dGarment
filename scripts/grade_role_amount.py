"""Paired verification of frozen donor-side and gather-amount exchanges."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from draw_role_amount import EARLY, LATE, exchange
from grade_contact_geometry import compare
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RAW, RULES, evaluate
from measure_external_fronts import key, train
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from verify_order_replays import matched, transitions

from sewable.gen.stitch_program import compact

ALL = (*LATE, *EARLY)
PAIRS = (
    ("hybrid", "learned"),
    ("hybrid", "table"),
    ("reverse", "table"),
    ("reverse", "learned"),
    ("learned", "table"),
    ("learned", "equal"),
    ("table", "equal"),
    ("hybrid", "equal"),
    ("fixed", "post"),
    ("fixed", "backoff"),
    ("learned", "fixed"),
    ("table", "backoff"),
    ("equal", "post"),
)


def strata(truth):
    ratios = [c.args["r"] for c in truth.constraints if c.type == "gather"]
    if not ratios:
        return "none"
    return "modal" if all(abs(r - 1.1) <= 1e-6 for r in ratios) else "other"


def changes(rules):
    a, b = rules["learned"], rules["table"]
    if exchange(a, b) != rules["hybrid"] or exchange(b, a) != rules["reverse"]:
        raise ValueError("Different intervention")
    c = Counter()
    for u, v in zip(a, b, strict=True):
        if not u and not v:
            k = "both_equal"
        elif not u:
            k = "only_table"
        elif not v:
            k = "only_learned"
        elif u[1] != v[1]:
            k = "opposite"
        else:
            k = "same_amount" if u[2] == v[2] else "swapped"
        c[k] += 1
    return dict(c)


def assess(job):
    row, ref, seen, stamp, source = job
    e = row["entry"]
    graph = structure(json.loads(ref["geometry_text"]))
    truth = reference(ref)
    j = row["pick"]
    plan = shape(row["beam"][j]["actions"]) if j is not None else None
    target = contour_key(*graph)
    exact = int(plan is not None and contour_key(*plan) == target)
    result = {
        "source": stamp,
        "input": source,
        "rank": row["rank"],
        "design": ref["design_id"],
        "support": "seen" if seen else "unseen",
        "gathers": strata(truth[1]),
        "unsigned": int(plan is not None and key(plan) == key(graph)),
        "signed": exact,
    }
    scores = {}
    raw = {}
    proof = {}
    states = {}
    if e["status"] != "ok":
        if e["status"] not in ("generation_rejected", "empty", "limit", "overflow"):
            raise ValueError("Unexpected rejection")
        scores = {
            m: {**dict.fromkeys(FIELDS, 0), "generation_rejected": 1} for m in ALL
        }
        states = {m: {} for m in ALL}
        raw = {m: dict.fromkeys(RAW, 0) for m in ALL}
        counts = {}
        proof = {"rejected": e["status"]}
    else:
        counts = changes(e["rules"])
        for owner, d in e["drafts"].items():
            names = LATE if owner == "free" else (owner,) * len(RULES)
            current = {k: e["steps"][m] for k, m in zip(RULES, names, strict=True)}
            v, tr = evaluate(
                ref, target, truth, {"drawing": d, "solutions": current}, exact
            )
            proof[owner] = {
                "initial": tr["initial"],
                "after": {m: tr[k] for k, m in zip(RULES, names, strict=True)},
            }
            for k, m in zip(RULES, names, strict=True):
                if m in scores:
                    continue
                scores[m] = v[k]
                raw[m] = v["raw"]
                states[m] = matched(d, current[k], tr["initial"], scores[m])
        for m in EARLY:
            owner = e["owners"][m]
            if e["rules"][m] != e["rules"][owner]:
                raise ValueError("Incorrect alias")
            scores[m] = scores[owner]
            states[m] = states[owner]
            raw[m] = raw[owner]
    return {
        **result,
        "counts": counts,
        "scores": scores,
        "raw": raw,
        "proof": proof,
        "moves": {a + "_" + b: transitions(states[a], states[b]) for a, b in PAIRS},
    }


def subsets(rows):
    yield "all", rows
    for k in ("seen", "unseen"):
        yield k, [r for r in rows if r["support"] == k]
    for k in ("none", "modal", "other"):
        yield k, [r for r in rows if r["gathers"] == k]
    yield "swapped", [r for r in rows if r["counts"].get("swapped", 0)]
    yield "unchanged", [r for r in rows if not r["counts"].get("swapped", 0)]


def tables(rows):
    summary = []
    moves = []
    seams = []
    plans = []
    for label, group in subsets(rows):
        if not group:
            continue
        base = {"support": label, "n": len(group)}
        plans.append(
            {
                **base,
                "signed": sum(r["signed"] for r in group),
                "unsigned": sum(r["unsigned"] for r in group),
                **{
                    k: sum(r["counts"].get(k, 0) for r in group)
                    for k in (
                        "both_equal",
                        "only_table",
                        "only_learned",
                        "opposite",
                        "same_amount",
                        "swapped",
                    )
                },
            }
        )
        results = {m: [r["scores"][m] for r in group] for m in ALL}
        for m, seq in results.items():
            q = aggregate([r["raw"][m] for r in group], RAW)
            summary.append(
                {
                    **base,
                    "method": m,
                    **{"raw_" + k: x for k, x in q.items()},
                    **aggregate(seq, FIELDS),
                }
            )
        for a, b in PAIRS:
            info = {**base, "method": a, "base": b}
            moves.extend(compare(results[a], results[b], info))
            seq = [r["moves"][a + "_" + b] for r in group]
            seams.append({**info, **{k: sum(v[k] for v in seq) for k in seq[0]}})
    return {
        "scores.csv": summary,
        "moves.csv": moves,
        "seams.csv": seams,
        "plans.csv": plans,
    }


def run(data, paired, refs, draw, out, first, workers):
    meta = read(draw / "protocol.json")
    src = read(draw / "all/done.json")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and 1 <= workers <= 4
        and meta["paired"] == digest(paired / "paired.json")
        and meta["training"] == digest(data / "protocol.json")
        and meta["code"] == digest(Path(__file__).with_name("draw_role_amount.py"))
        and meta["helpers"] == signature(meta["helpers"])
        and src["source"] == digest(draw / "protocol.json")
        and len(src["files"]) == 500 - SIZE
    ):
        raise ValueError("Changed predictions")
    cases = cohort(paired, refs)
    known = train(data, meta["paired"])
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(draw / "all/done.json"),
            "refs": digest(refs),
            "helpers": signature(
                (
                    "verify_order_replays",
                    "grade_port_stream",
                    "grade_contact_geometry",
                    "grade_direct_control",
                    "measure_external_fronts",
                    "score_anonymous_beam",
                    "score_stitch_program",
                    "score_stitch_vertex",
                    "score_coupled_images",
                    "run_free_boundary",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Different pilot")
    inputs = {}
    jobs = []
    for i in range(SIZE + 1, 1 + (SIZE + 8 if first else 500)):
        name = f"case_{i:03d}.json"
        ref = cases[i - 1]
        row = checked(draw, src["files"], i)
        inputs[name] = src["files"][name]
        if not first and i <= SIZE + 8:
            checked(out, pilot["files"], i)
        else:
            seen = key(structure(json.loads(ref["geometry_text"]))) in known
            jobs.append((row, ref, seen, stamp, inputs[name]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for count, v in enumerate(pool.map(assess, jobs), 1):
            record_json(out / f"case_{v['rank']:03d}.json", json.loads(compact(v)))
            if count % 4 == 0:
                print(v["rank"], flush=True)
    rows = []
    files = {}
    for name, h in inputs.items():
        r = read(out / name)
        if (
            r["source"] != stamp
            or r["input"] != h
            or r["design"] != cases[r["rank"] - 1]["design_id"]
        ):
            raise ValueError("Changed input")
        rows.append(r)
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "paired", "refs", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
