"""Can independent choices among aligned estimates recover a whole garment?"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, match, rings
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import grade_deleted_gathers as prior
from experiments.structure import grade_partial_vote as prev
from experiments.structure import predict_deleted_gathers as src
from experiments.structure import receiver_intervention as aligned
from sewable.gen.stitch_program import compact

base = src.base
cap = prev.cap
STUDY = src.model.STUDY + "/gather_mixtures"
SPEC = Path("docs/gather-mixtures.md")
PRED = prior.PRED
PRIOR = prior.PRIOR
GRADE = "13eda1ba946486062452df1354e2ac1c0588a4e131fade4dc01bed8f8f57047b"
READERS = tuple(m for m in src.ARMS if m != "shift")
LEVELS = ("original", "single", "select", "blend", "free", "direction")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prior": GRADE,
        "inputs": prior.protocol(features, paired, refs),
    }


def hits(v, t, length):
    return abs(v - t) * length / t <= 3


def alternatives(t, length, v):
    best = min(v, key=lambda x: (abs(x - t), x))
    clipped = max(min(v), min(max(v), t))
    out = {"free": t}
    if hits(clipped, t, length):
        out["blend"] = clipped
    if hits(best, t, length):
        out["select"] = best
    return out


def menus(domain, gold, lookup, cmd):
    choices = {}
    subsets = {m: {p: [] for p in domain} for m in LEVELS[2:5]}
    for p, candidates in domain.items():
        for row in candidates:
            allowed = set(subsets)
            for edge, label in row[4].items():
                key = label[0][:4]
                j = lookup[key]
                if (edge, j) not in choices:
                    kind, _, t, length = gold[1][edge[0]][2]
                    v = [cmd[m][j] for m in READERS]
                    if kind == "gather":
                        out = alternatives(t, length, [a[2] for a in v])
                    else:
                        if any(a != v[0] for a in v):
                            raise ValueError("Changed non-gather")
                        ok = (
                            kind == "seam_equal"
                            or abs(v[0][2] - t) * length / (1 + t) <= 3
                        )
                        out = dict.fromkeys(subsets, None) if ok else {}
                    choices[edge, j] = out
                allowed.intersection_update(choices[edge, j])
            for m in allowed:
                subsets[m][p].append(row)
    return subsets, choices


def proof(plan, lookup, choices, witness, mode, gold):
    selected = {}
    ops = list(plan["operations"])
    for row in witness.values():
        for edge, label in row[4].items():
            j = lookup[label[0][:4]]
            if selected.setdefault(j, edge) != edge:
                raise ValueError("Conflicting assignment")
            t = choices[edge, j][mode]
            if t is not None:
                if ops[j][0] != "gather":
                    raise ValueError("Changed ease")
                ops[j] = [*ops[j][:2], t]
    if len(selected) != len(ops):
        raise ValueError("Partial proof")
    pred = annotated(cap.grade.layout(plan), ops=ops)
    if match(rings(pred, False), rings(gold, False)) != 4:
        raise ValueError("Witness fails independent check")
    return {"commands": ops, "edges": [selected[j] for j in range(len(ops))]}


def local_counts(cmd, gold, alignment):
    counts = Counter(dict.fromkeys(("total", "union", "shared", *READERS), 0))
    check = Counter()
    for j, edge, length in alignment:
        kind, _, t, r = gold[1][tuple(edge[0])][2]
        if length != r:
            raise ValueError("Receiver drift")
        if kind != "gather":
            continue
        counts["total"] += 1
        good = [m for m in READERS if hits(cmd[m][j][2], t, length)]
        check.update(good)
        if good:
            counts["union"] += 1
            counts[good[0] if len(good) == 1 else "shared"] += 1
    return dict(counts), check


def evaluate(plan, cmd, gold, bank, record, swap, aligned_proof):
    original = record["original"]
    success = {m: record[m]["amount"] for m in READERS}
    counts = {
        "original": success["original"],
        "direct": success["direct"],
        "single": max(success.values()),
        "direction": original["direction"],
    }
    proofs = {}
    if counts["direction"]:
        local = prev.prev.prior.prev.panels(plan)
        domain = cap.domain(aligned.mask(gold), bank, cap.index(local, False), False, 3)
        lookup = {k: j for k, j, _ in src.src.ordered(plan["stitches"])}
        if len(lookup) != len(plan["stitches"]):
            raise ValueError("Duplicate lookup")
        subsets, choices = menus(domain, gold, lookup, cmd)
        for m, d in subsets.items():
            state, witness, n = cap.search(d)
            if state < 0:
                raise ValueError("Unresolved correspondence")
            counts[m] = state
            proofs[m] = {
                "nodes": n,
                "witness": proof(plan, lookup, choices, witness, m, gold)
                if state
                else None,
            }
    else:
        counts.update(dict.fromkeys(LEVELS[2:5], 0))
    if counts["free"] < swap["gather"] or counts["single"] < counts["direct"]:
        raise ValueError("Lost a known witness")
    if any(counts[x] < counts[y] for x, y in zip(LEVELS[1:], LEVELS[:-1], strict=True)):
        raise ValueError("Invalid inclusion")
    overlap, check = local_counts(
        cmd, gold, aligned_proof["alignment"] if aligned_proof else []
    )
    if overlap["total"] != original["num"] or any(
        record[m]["hit"] != check[m] for m in READERS
    ):
        raise ValueError("Local check changed")
    return counts, proofs, overlap


def rows(features, root, paired, refs, ids):
    ar = src.beam.src.archive
    pred = ar(root, src.STUDY, src.protocol(features, paired), PRED)
    actual = ar(root, prior.STUDY, prior.protocol(features, paired, refs), GRADE)
    grades = ar(root, prev.STUDY, prev.protocol(features, paired, refs), aligned.PRIOR)
    checks = ar(root, aligned.STUDY, aligned.protocol(features, paired, refs), PRIOR)
    plans = ar(
        root,
        src.reader.source.STUDY,
        src.reader.source.protocol(features, paired),
        src.reader.PRED,
    )
    fixed = ar(
        root, src.reader.STUDY, src.reader.protocol(features, paired), src.ORIGINAL
    )
    bank, _ = src.oracle.catalog(paired)
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = pred, grades, checks, plans, fixed, actual
        y, a, z, b, c, g = [checked(*v, i) for v in archives]
        if g["input"] != [v[1][f] for v in archives[:-1]]:
            raise ValueError("Wrong S88 grade")
        inputs = [plans[1][f], fixed[1][f]]
        if (
            a["input"][1:3] != inputs
            or y["input"] != inputs
            or z["input"] != [grades[1][f], *inputs]
        ):
            raise ValueError("Archive mismatch")
        choices = src.reader.unpack(c["entries"], bank)
        ref = truth[i - 1]
        gold = annotated(
            cap.old.structure(json.loads(ref["geometry_text"])),
            truth=cap.old.expected(*cap.old.reference(ref)),
        )
        scores = {}
        proofs = {}
        overlap = {}
        for p in src.PLANS:
            plan = prev.prev.prior.first(b["proposals"][p])
            scores[p], proofs[p], overlap[p] = evaluate(
                plan,
                y["outputs"][p]["commands"],
                gold,
                choices,
                g["scores"][p],
                z["scores"][p],
                z["proofs"][p],
            )
        yield {
            "rank": i,
            "input": [x[1][f] for x in archives],
            "scores": scores,
            "proofs": proofs,
            "overlap": overlap,
            **{k: a[k] for k in ("group", "novel", "unseen")},
        }


def gate(a, b):
    for m in ("select", "blend"):
        if (
            2 * (a[m] - a["original"]) >= a["free"] - a["original"]
            and min(z[m] - z["direct"] for z in (a, b)) >= 10
        ):
            return m
    return "neither"


def tables(result):
    rows_out = []
    pairs = []
    overlap = []
    results = {}
    for tag, n in prev.prev.prior.prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        for p in src.PLANS:
            h = {"subset": tag, "plan": p, "n": n}
            v = [r["scores"][p] for r in part]
            sums = {m: sum(z[m] for z in v) for m in ("direct", *LEVELS)}
            if tag == "all":
                results[p] = sums
            rows_out.append({**h, **sums})
            local = [r["overlap"][p] for r in part]
            overlap.append({**h, **{k: sum(z[k] for z in local) for k in local[0]}})
            tests = [
                *zip(LEVELS[1:], LEVELS[:-1], strict=True),
                ("select", "direct"),
                ("blend", "direct"),
                ("free", "original"),
            ]
            diff = np.array([[z[m] - z[c] for m, c in tests] for z in v])
            ci = cluster([r["group"] for r in part], diff)
            pairs.extend(
                {
                    **h,
                    "method": m,
                    "control": c,
                    "gain": int(sum(x > 0)),
                    "loss": int(sum(x < 0)),
                    **z,
                }
                for (m, c), x, z in zip(tests, diff.T, ci, strict=True)
            )
    return {
        "gather_mixtures.csv": rows_out,
        "gather_mixtures_pairs.csv": pairs,
        "gather_mixtures_overlap.csv": overlap,
        "gather_mixtures_gate.csv": [
            {"decision": gate(*(results[p] for p in src.PLANS))}
        ],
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
