"""Evaluate split graph and placement budgets from sealed predictions."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import grade_graph_reserve as prior
from experiments.structure import predict_split_assembly as src
from sewable.gen.stitch_program import compact

base = src.base
cap = prior.cap
STUDY = src.STUDY + "_grade"
PRED = "e5ea6664a08a12e879f003864c77d22966cec46af4b82a107f6e98e27472f651"
PRIOR = "05da19c0a90d5705284d79a50fa0de7babdf0fc32d069a48844bb5a1efa69001"
METRICS = ("graph", "exact", "direction", "amount")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "pred": PRED,
        "pred_protocol": src.protocol(features, paired),
        "prior": PRIOR,
        "prior_protocol": prior.protocol(features, paired, refs),
    }


def slices(m, blocks):
    if m == "flat":
        for n in (4, 16):
            yield f"flat{n}", n, blocks[0][:n]
    else:
        for g, b in ((4, 1), (2, 2), (1, 4), (4, 4)):
            yield f"{m}{g}x{b}", g * b, [r for block in blocks[:g] for r in block[:b]]


def summarize(items, n, limit):
    if len(items) > n:
        raise ValueError("Oversized list")
    return {
        "cap": limit,
        "returned": len(items),
        "short": int(len(items) < n),
        **{"first_" + k: items[0][k] if items else 0 for k in METRICS},
        **{k: max((r[k] for r in items), default=0) for k in METRICS},
    }


def transitions(s, before, rec, goal, verify, opts, choices):
    pool = rec["pool"]
    if (
        len(pool) > 32
        or rec["nodes"] > 20000
        or any(x["score"] < y["score"] for x, y in itertools.pairwise(pool))
    ):
        raise ValueError("Invalid enumeration")
    plans = [prior.rebuild(x, opts, choices)["plan"] for x in pool]
    if len({src.src.named(r) for r in plans}) != len(pool):
        raise ValueError("Repeated name")
    ids = [verify.index(cap.grade.layout(r)) for r in plans]
    if s["star4x1"]["graph"] != int(goal in ids[:4]):
        raise ValueError("Top graphs drifted")
    old = before["pool"]["pool_hit"]
    lost = (
        s["flat4"]["exact"]
        and s["reserve4x1"]["graph"]
        and not s["reserve4x1"]["exact"]
    )
    return {
        "joint32": old,
        "star32": int(goal in ids),
        "new32": int(goal in ids and not old),
        "lost32": int(goal not in ids and old),
        "distinct32": len(set(ids)),
        "returned32": len(ids),
        "lost_boundary": int(lost),
        "recovered": int(lost and s["reserve4x4"]["exact"]),
        "cap32": rec["limit"],
    }


def grader(opts, choices, vocab, gold, cat, target, verify, goal):
    cache = {}

    def grade(item):
        key = (tuple(item["ids"]), item["score"])
        if key not in cache:
            entry = prior.rebuild(item, opts, choices)
            _, proof = prior.prior.evaluate(
                {"limit": 0, "plans": [entry]}, choices, vocab, gold, cat, target
            )
            if proof[0]["graph"] != int(
                verify.index(cap.grade.layout(entry["plan"])) == goal
            ):
                raise ValueError("Graph disagreement")
            cache[key] = proof[0]
        return cache[key]

    return grade


def rows(features, root, paired, refs, ids):
    ar = src.beam.src.archive
    pred = ar(root, src.STUDY, src.protocol(features, paired), PRED)
    grades = ar(root, prior.STUDY, prior.protocol(features, paired, refs), PRIOR)
    original = ar(root, src.src.STUDY, src.src.protocol(features, paired), src.PRED)
    fixed = ar(
        root,
        src.reader.STUDY,
        src.reader.protocol(features, paired),
        src.src.prior.PRED,
    )
    raw, bank = src.model.train(paired, 10000)
    vocab = {(p, src.model.untyped(v)) for p, v in raw}
    opts = sorted(vocab)
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = pred, grades, original, fixed
        y, a, z, b = [checked(*v, i) for v in archives]
        j = (i - 1 + 250) % 500 + 1
        if (
            y["input"] != [original[1][f], fixed[1][f]]
            or [a["input"][0], a["input"][3]] != y["input"]
            or y["shift_query"] != j
        ):
            raise ValueError("Archive mismatch")
        donor = checked(*pred, j)
        choices = src.reader.unpack(b["entries"], bank)
        ref = truth[i - 1]
        obj = cap.old.structure(json.loads(ref["geometry_text"]))
        gold = annotated(obj, truth=cap.old.expected(*cap.old.reference(ref)))
        cat = src.src.iso.Refined()
        target = cat.index(obj)
        verify = prior.Verify()
        goal = verify.index(obj)
        scores = {}
        proofs = {}
        grade = grader(opts, choices, vocab, gold, cat, target, verify, goal)

        old = z["enumeration"]
        parents = {
            "star": y["enumeration"]["pool"][:4],
            "shift": donor["enumeration"]["pool"][:4],
            **{
                m: [old["pool"][t] for t in old["choice"][q]]
                for m, q in (("joint", "named"), ("reserve", "reserve"))
            },
        }
        for m in src.ARMS:
            proposal = y["proposals"][m]
            blocks = []
            seen = set()
            if len(proposal["blocks"]) != (1 if m == "flat" else len(parents[m])):
                raise ValueError("Block count")
            for pos, block in enumerate(proposal["blocks"]):
                items = block["rows"]
                if (
                    len(items) > (16 if m == "flat" else 4)
                    or block["nodes"] > 20000
                    or any(
                        x["score"] < v["score"] for x, v in itertools.pairwise(items)
                    )
                ):
                    raise ValueError("Invalid ranking")
                for x in items:
                    if m != "flat" and src.name(opts, x["ids"]) != src.name(
                        opts, parents[m][pos]["ids"]
                    ):
                        raise ValueError("Wrong parent")
                    key = src.key(opts, x["ids"])
                    if key in seen:
                        raise ValueError("Duplicate layout")
                    seen.add(key)
                blocks.append([grade(x) for x in items])
            proofs[m] = blocks
            for method, n, items in slices(m, blocks):
                scores[method] = summarize(items, n, proposal["limit"])
                baseline = {
                    "flat4": "cyclic",
                    "joint4x1": "named",
                    "reserve4x1": "reserve",
                }.get(method)
                if baseline and items != a["proofs"][baseline]:
                    raise ValueError("S91 mismatch")
        pool = transitions(scores, a, y["enumeration"], goal, verify, opts, choices)
        yield {
            "rank": i,
            "input": [v[1][f] for v in archives] + [pred[1][f"case_{j:03d}.json"]],
            "pool": pool,
            "scores": scores,
            "proofs": proofs,
            **{k: a[k] for k in ("group", "novel", "unseen")},
        }


def gate(full, novel, pool):
    def advance(m):
        x = m + "4x4"
        return int(
            novel[x]["exact"] >= novel["flat16"]["exact"] + 3
            and all(full[x][k] >= full["flat16"][k] - 5 for k in ("exact", "amount"))
            and not full[x]["cap"]
        )

    g = "star4x1"
    return {
        "graph": int(
            novel[g]["graph"] >= novel["joint4x1"]["graph"] + 3
            and novel[g]["graph"] > novel["shift4x1"]["graph"]
            and full[g]["graph"] >= full["joint4x1"]["graph"] - 5
            and not full[g]["cap"]
        ),
        **{m: advance(m) for m in ("joint", "reserve", "star")},
        "recovery": int(2 * pool["recovered"] >= pool["lost_boundary"]),
    }


def tables(result):
    out = []
    pairs = []
    pools = {}
    cells = {}
    for tag, n in prior.prior.prior.prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        h = {"subset": tag, "n": n}
        cells[tag] = {}
        for m in part[0]["scores"]:
            v = [r["scores"][m] for r in part]
            row = {**h, "method": m, **{k: sum(r[k] for r in v) for k in v[0]}}
            cells[tag][m] = row
            out.append(row)
        pools[tag] = {
            **h,
            **{k: sum(r["pool"][k] for r in part) for k in part[0]["pool"]},
        }
        tests = [
            (m, "flat16" if m.endswith("4x4") else "flat4", k)
            for m in cells[tag]
            if not m.startswith("flat")
            for k in METRICS
        ]
        tests.extend(
            ("star" + x, c + x, k)
            for x in ("4x1", "4x4")
            for c in ("joint", "shift")
            for k in METRICS
        )
        diff = np.array(
            [[r["scores"][m][k] - r["scores"][c][k] for m, c, k in tests] for r in part]
        )
        ci = cluster([r["group"] for r in part], diff)
        pairs.extend(
            {
                **h,
                "method": m,
                "control": c,
                "metric": k,
                "gain": int(sum(x > 0)),
                "loss": int(sum(x < 0)),
                **z,
            }
            for (m, c, k), x, z in zip(tests, diff.T, ci, strict=True)
        )
    if pools["all"]["lost_boundary"] != 35:
        raise ValueError("Changed historical cohort")
    return {
        "split_assembly.csv": out,
        "split_assembly_pairs.csv": pairs,
        "split_assembly_pool.csv": list(pools.values()),
        "split_assembly_gate.csv": [gate(cells["all"], cells["novel"], pools["all"])],
    }


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
