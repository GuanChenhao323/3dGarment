"""Compare confidence and cap policies under fixed native codes and independent development labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_completed_pairs import ARMS
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_completed_pairs import unpack_one
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, evaluate
from predict_stitch_program import digest, record_json
from replay_completed_t2 import replay
from score_coupled_images import cohort
from score_live_address import cohorts
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from select_ease import CUT
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact, expand

METHODS = ("zero", "full", "gate", "half", "both")
SLOTS = {"gate": "equal", "half": "program", "both": "measured"}
EXTRA = (
    "fix",
    "harm",
    "use",
    "new_use",
    "lost_use",
    "call_harm",
    "aligned_harm",
    "collateral",
    "native",
)
BIN = (
    "calls",
    "unmatched",
    "wrong",
    "reversed",
    "aligned",
    "overshoot",
    "fix",
    "harm",
    "use",
    "new_use",
    "lost_use",
)


def inspect(d, codes, conf, sol, ops, scores):
    buckets = {k: dict.fromkeys(BIN, 0) for k in ("low", "high")}
    metrics = {k: dict.fromkeys(EXTRA, 0) for k in METHODS}
    if not scores["zero"]["valid"] or not any(c and c[0] == "ease" for c in codes):
        if any(scores[k]["over"] != scores["zero"]["over"] for k in METHODS):
            raise ValueError("Out of scope")
        return metrics, buckets
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    guessed = expand(obj, codes)
    truth = {pair(*o[1:3]): j for j, o in enumerate(ops)}
    if len(truth) != len(ops):
        raise ValueError("Repeated reference")
    hit = {}
    aligned = set()
    for o, x in zip(guessed, conf, strict=True):
        if o[0] != "ease":
            continue
        group = "high" if x >= CUT else "low"
        b = buckets[group]
        b["calls"] += 1
        j = truth.get(pair(*o[1:3]))
        if j is None:
            b["unmatched"] += 1
            continue
        hit[j] = group
        if ops[j][0] != "ease":
            b["wrong"] += 1
        elif tuple(ops[j][1]) != tuple(o[1]):
            b["reversed"] += 1
        else:
            aligned.add(j)
            b["aligned"] += 1
            b["overshoot"] += int(o[3] > ops[j][3])
    flags = {}
    for k in METHODS:
        if not scores[k]["valid"]:
            raise ValueError("Missing paired projection")
        q = restore(p, **sol[k]["step"])
        bad = {j for j, o in enumerate(ops) if residual(q, o) > 3}
        if len(bad) != scores[k]["over"]:
            raise ValueError("Residual drift")
        usable = {
            j
            for j in aligned - bad
            if q.edge(tuple(ops[j][1])).length() - q.edge(tuple(ops[j][2])).length() > 3
        }
        flags[k] = (bad, usable)
    bad0, use0 = flags["zero"]
    for k, (bad, use) in flags.items():
        sets = {
            "fix": bad0 - bad,
            "harm": bad - bad0,
            "use": use,
            "new_use": use - use0,
            "lost_use": use0 - use,
        }
        metrics[k].update({key: len(t) for key, t in sets.items()})
        metrics[k].update(
            call_harm=len((bad - bad0) & hit.keys()),
            aligned_harm=len((bad - bad0) & aligned),
            collateral=len((bad - bad0) - hit.keys()),
        )
        if k == "full":
            for key, t in sets.items():
                for j in t & hit.keys():
                    buckets[hit[j]][key] += 1
    return metrics, buckets


def grade_one(task):
    meta, p, d, g, r, s, n, ref = task
    result = {}
    proofs = {}
    bins = {}
    for m in ARMS:
        z = d["entries"][d["owners"][m]]
        draft = z["free"]
        codes = p["pair"][m]
        tr = r["proof"][m]
        if "reuse" in tr:
            tr = r["proof"][tr["reuse"]]
        before = tr["initial"]
        ops = before["ops"] if before else []
        arm = s["arms"][m]
        sol = {
            "zero": z["solutions"]["program"],
            "full": tr["full"],
            **arm["solutions"],
        }
        scores = {"zero": g["scores"][m + "_pred"], "full": r["scores"][m + "_full"]}
        native = {k: n["values"][m + "_" + k]["native"] for k in scores}
        for k in scores:
            if any(n["values"][m + "_" + k][v] != scores[k][v] for v in FIELDS):
                raise ValueError("Changed anchor")
        if any(sol[k] not in (sol["zero"], sol["full"]) for k in SLOTS):
            target = contour_key(*structure(json.loads(ref["geometry_text"])))
            values, trace = evaluate(
                ref,
                target,
                reference(ref),
                {"drawing": draft, "solutions": {v: sol[k] for k, v in SLOTS.items()}},
                g["exact"][m],
            )
            if compact(trace["initial"]) != compact(before):
                raise ValueError("Changed transfer")
            proofs[m] = trace
        for k, slot in SLOTS.items():
            same = next((a for a in scores if sol[k] == sol[a]), None)
            if same:
                scores[k] = scores[same]
                native[k] = native[same]
            else:
                scores[k] = unpack_one(values, slot)
                native[k] = replay(draft, codes, sol[k], ops, scores[k])["native"]
        metrics, bins[m] = inspect(draft, codes, arm["confidence"], sol, ops, scores)
        for k in METHODS:
            result[m + "_" + k] = {**scores[k], **metrics[k], "native": native[k]}
    return {**meta, "values": result, "proof": proofs, "bins": bins}


def report(rows):
    summary = []
    paired = []
    bins = []
    for tag, group in cohorts(rows):
        for m in ARMS:
            for band in ("low", "high"):
                bins.append(
                    {
                        "support": tag,
                        "method": m,
                        "subset": band,
                        "n": len(group),
                        **{
                            key: sum(r["bins"][m][band][key] for r in group)
                            for key in BIN
                        },
                    }
                )
            for k in METHODS:
                name = m + "_" + k
                seq = [r["values"][name] for r in group]
                extra = EXTRA
                summary.append(
                    {
                        "support": tag,
                        "method": name,
                        "n": len(seq),
                        **aggregate(seq, FIELDS + extra),
                    }
                )
                for c in (
                    ("zero", "full", "gate", "half")
                    if k == "both"
                    else ("zero", "full")
                ):
                    if k == c or k == "zero":
                        continue
                    b = m + "_" + c
                    for key in ("native", "t2", "strict", "verified"):
                        differences = [
                            r["values"][name][key] - r["values"][b][key] for r in group
                        ]
                        paired.append(
                            {
                                "support": tag,
                                "method": name,
                                "control": b,
                                "metric": key,
                                "n": len(group),
                                "gain": differences.count(1),
                                "loss": differences.count(-1),
                            }
                        )
    return {"summary.csv": summary, "paired.csv": paired, "confidence.csv": bins}


def run(paired, refs, solved, native, pred, draw, grade, endpoint, out, first, workers):
    args = [
        (pred, "predict_completed_pairs"),
        (draw, "draw_completed_pairs"),
        (grade, "grade_completed_pairs"),
        (endpoint, "check_completed_pairs"),
        (solved, "select_ease"),
        (native, "grade_bounded_ease"),
    ]
    part = "first" if first else "all"
    meta, files = zip(*(inputs(z, part, m) for z, m in args), strict=True)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[2]["paths"] != meta[3]["paths"]
        or meta[2]["refs"] != meta[3]["refs"]
        or meta[2]["refs"] != digest(refs)
        or meta[3]["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Different sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[2]["helpers"],
                **meta[3]["helpers"],
                **meta[4]["helpers"],
                **meta[5]["helpers"],
                **signature(
                    tuple(m for _, m in args)
                    + (
                        "replay_t2_sources",
                        "free_boundary_lengths",
                        "replay_completed_t2",
                        "compare_visible_repairs",
                        "solve_local_seam_graph",
                    )
                ),
            },
            "inputs": [digest(z / "protocol.json") for z, _ in args],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    sealed = {}
    tasks = []
    references = cohort(paired, refs)
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        p, d, g, r, s, n = [
            checked(z, h, i) for (z, _), h in zip(args, files, strict=True)
        ]
        if not (
            d["input"] == r["base"] == files[0][f.name]
            and g["input"] == r["input"] == files[1][f.name]
            and r["path"] == g["path"]
            and s["input"] == [h[f.name] for h in files[:2]]
            and n["input"][:4] == [h[f.name] for h in files[:4]]
        ):
            raise ValueError("Changed pairing")
        row = {
            "rank": i,
            "source": stamp,
            "input": [h[f.name] for h in files],
            **{k: g[k] for k in ("population", "novel", "unseen")},
        }
        tasks.append((row, p, d, g, r, s, n, references[i - 1]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(grade_one, tasks), 1):
            f = out / f"case_{i:03d}.json"
            # JSON stores edge addresses as arrays even when transfer returns tuples.
            record_json(f, json.loads(compact(row)))
            del row["proof"]
            rows.append(row)
            sealed[f.name] = digest(f)
            if i % 50 == 0:
                print(i, flush=True)
    finish(out, part, sealed, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "paired",
        "refs",
        "solved",
        "native",
        "pred",
        "draw",
        "grade",
        "endpoint",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
