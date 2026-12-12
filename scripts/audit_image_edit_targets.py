"""Replay the first predicted gather edit on all image drafts with a training-mode control."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_stitch_novelty import records
from edit_image_gathers import ARMS, METHOD, requests
from generate_coupled_panels import programs
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import restore
from score_coupled_images import displacement
from score_given_incidence import bad, key
from solve_local_seam_graph import residual, solve_local
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

METHODS = (*ARMS, "training_mode")
COLUMNS = ["proposed", "unmatched", "wrong", "correct", "common", "already", "target_ok", "moved", "below_floor", "failed", "harmed", "new_cut", "local_ok", "rescued", "lost"]


def training_mode(paired):
    path = paired / "program.train.jsonl"
    if read(paired / "paired.json")["train"]["program"]["sha256"] != digest(path):
        raise ValueError("Training programs changed")
    counts = Counter()
    for r in records(path):
        if r["split"] != "train":
            raise ValueError("Development leakage")
        counts.update(
            x[2]
            for x in json.loads(target_of(r))["relations"]
            if x and x[0] == "gather"
        )
    return counts.most_common(1)[0][0]


def target(oracle, op):
    other = next((v for v in oracle if key(v) == key(op)), None)
    if other is None:
        return "unmatched", None
    if other[0] != "gather" or tuple(other[1]) != tuple(op[1]):
        return "wrong", None
    return "correct", other


def evaluate(i, p, ops, oracle, mode, stable, edits):
    table = []
    trace = {}
    if any(x[0] == "gather" for x in ops):
        j, plans = requests(p, ops)
        op = ops[j]
        prior = list(ops)
        prior[j] = [*op[:3], mode * 1.05]
        plans["training_mode"] = prior
        state, ref = target(oracle, op)
        before = bad(p, oracle)
        issues = failures(p)
        if ref:
            goal = [*ref[:3], ref[3] * 1.05]
            initial = residual(p, goal)
    else:
        plans = None
    for m in METHODS:
        row = {
            "rank": i,
            "method": m,
            "stable": int(stable),
            **dict.fromkeys(COLUMNS, 0),
        }
        table.append(row)
        if plans is None:
            continue
        row.update(proposed=1)
        row[state] = 1
        if ref:
            row.update(common=int(ref[3] == mode), already=int(initial <= 3))
        program = plans[m]
        if program is None:
            row["below_floor"] = 1
            continue
        try:
            q = p if m == "unchanged" else solve_local(p, program)
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            row["failed"] = 1
            trace[m] = {"error": str(exc)}
            continue
        if stable and m in ARMS:
            saved = read(edits / f"{i:03d}_{m}/result.json")
            if json.loads(compact(q.to_json())) != saved["pattern"]:
                raise ValueError("Original edit did not replay")
        shift = displacement(p, q)
        if shift > 10.00001:
            raise ValueError("Exceeded motion")
        harmed = sorted(
            k for k in bad(q, oracle) - before if not ref or key(oracle[k]) != key(op)
        )
        introduced = bool(failures(q) - issues)
        row.update(
            moved=int(shift > 1e-7), harmed=int(bool(harmed)), new_cut=int(introduced)
        )
        trace[m] = {
            "harmed": harmed,
            "motion": shift,
            "request": program[j],
            "vertices": {
                k: v.vertices.tolist()
                for k, v in q.panels.items()
                if (v.vertices != p.panels[k].vertices).any()
            },
        }
        if ref:
            end = residual(q, goal)
            ok = end <= 3 and not harmed and not introduced
            row.update(
                target_ok=int(end <= 3),
                local_ok=int(ok),
                rescued=int(ok and initial > 3),
                lost=int(not ok and initial <= 3),
            )
            trace[m].update(initial=initial, final=end)
    return table, trace


def totals(data):
    out = []
    for group in ("total", "stable", "common", "other"):
        for arm in METHODS:
            selected = [
                r
                for r in data
                if r["method"] == arm
                and (
                    group == "total"
                    or (group == "stable" and r["stable"])
                    or (group == "common" and r["common"])
                    or (group == "other" and r["correct"] and not r["common"])
                )
            ]
            out.append(
                {
                    "group": group,
                    "method": arm,
                    "n": len(selected),
                    **{k: sum(r[k] for r in selected) for k in COLUMNS},
                }
            )
    return out


def run(paired, rules, panels, score, shape, edits, out, pilot):
    base = read(edits / "protocol.json")
    if (
        base["shape"] != digest(shape / "scores.csv")
        or digest(shape / "protocol.json") != base["config"]
        or read(panels / "protocol.json")["rules"] != digest(rules / "protocol.json")
        or digest(rules / "rules.json") != read(rules / "protocol.json")["rules"]
        or read(score / "protocol.json")["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed proposals")
    mode = training_mode(paired)
    labels = read(rules / "rules.json")
    ranks = base["ranks"]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "edits": digest(edits / "protocol.json"),
            "mode": mode,
            "paired": digest(paired / "paired.json"),
        },
    )
    table = []
    ids = sorted(set(range(1, 9)) | set(ranks[:2])) if pilot else range(1, 501)
    for i in ids:
        name = f"case_{i:03d}.json"
        h = [digest(d / name) for d in (panels, score, shape)]
        saved = out / name
        if not saved.exists():
            original = read(shape / name)
            if original["hashes"][1:] != h[:2] or labels[i - 1]["rank"] != i:
                raise ValueError("Wrong design")
            g = read(panels / name)["variants"][METHOD]["geometry"]
            oracle = original["trace"]["coupled_" + METHOD]["oracle"]
            s = {
                **read(score / name)["trace"][METHOD],
                "bad": original["trace"]["coupled_" + METHOD]["bad"],
            }
            source = read(panels / name)
            if source["rank"] != i:
                raise ValueError("Mismatched design")
            p = restore(g, s, oracle)
            ops = programs(g, labels[i - 1])[METHOD]
            data, trace = evaluate(i, p, ops, oracle, mode, i in ranks, edits)
            record_json(saved, {"hashes": h, "rows": data, "trace": trace})
        x = read(saved)
        if x["hashes"] != h or [(r["rank"], r["method"]) for r in x["rows"]] != [
            (i, m) for m in METHODS
        ]:
            raise ValueError("Wrong checkpoint")
        table.extend(x["rows"])
        if i % 50 == 0:
            print(i, flush=True)
    write(out / ("pilot.csv" if pilot else "summary.csv"), totals(table))
    print("complete", len(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "rules", "panels", "score", "shape", "edits", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
