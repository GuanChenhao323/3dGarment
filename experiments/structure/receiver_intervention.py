"""Diagnose privileged receiver lengths on frozen S86 layouts."""

import argparse
import json
from collections import defaultdict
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

from experiments.structure import grade_partial_vote as prev
from experiments.structure import predict_partial_vote as src
from sewable.gen.stitch_program import compact

base = src.base
cap = prev.cap
STUDY = src.model.STUDY + "/receiver_intervention"
SPEC = Path("docs/receiver-intervention.md")
PRIOR = "0813875997710103d05d35a5fc1d626f65451273550b38903807f3bbe8bc57f2"
ARMS = ("original", "frequency", "receiver", "rotated", "gather", "ease", "both")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prior": PRIOR,
        "protocol": prev.protocol(features, paired, refs),
    }


def vote(obs, nums, median):
    delta = [0] * (len(nums) + 1)
    for item in obs:
        lo, hi = src.search.interval(item, nums)
        delta[lo] += 1
        delta[hi] -= 1
    total = 0
    best = None
    for t, change in zip(nums, delta[:-1], strict=True):
        total += change
        key = (-total, t != median, abs(t - median), t)
        if best is None or key < best:
            best = key
    return best[-1]


def closest(obs, length, rotate):
    n = len(obs)
    offset = n // 2 if rotate else 0
    d = np.abs(np.roll(np.asarray([z[2] for z in obs]), -offset) - length)
    return [obs[i] for i in np.argsort(d, kind="stable")[:64]]


class Reader:
    def __init__(self, charts, values):
        self.values = values
        self.obs = defaultdict(list)
        self.full = {}
        for row in charts:
            for k, z in row.items():
                if z[0]:
                    self.obs[k, z[0]].append(z)

    def predict(self, k, c, median, length):
        data = self.obs[k, c]
        if not data or not np.isfinite(length) or length < 0:
            raise ValueError("Invalid length stratum")
        nums = self.values[k][c]
        if (k, c) not in self.full:
            self.full[k, c] = vote(data, nums, median)
        return {
            "frequency": self.full[k, c],
            "receiver": vote(closest(data, length, False), nums, median),
            "rotated": vote(closest(data, length, True), nums, median),
        }


def mask(gold):
    return gold[0], {
        e: (p, f, (a, b, 1.0, 1.0)) for e, (p, f, (a, b, _, _)) in gold[1].items()
    }


def assignment(plan, gold, bank):
    local = prev.prev.prior.prev.panels(plan)
    domain = cap.domain(mask(gold), bank, cap.index(local, False), False, 3)
    state, witness, _ = cap.search(domain)
    if state != 1:
        raise ValueError("Lost direction")
    edges = {}
    for row in witness.values():
        for edge, (k, _) in row[4].items():
            if edges.setdefault(k[:4], edge) != edge:
                raise ValueError("Inconsistent map")
    if len(edges) != len(plan["stitches"]):
        raise ValueError("Incomplete map")
    return edges


def evaluate(plan, old, gold, bank, reader):
    if not old["direction"]:
        if old["amount"]:
            raise ValueError("Wrong stage")
        return dict.fromkeys(ARMS, 0), None
    edges = assignment(plan, gold, bank)
    commands = {m: list(plan["operations"]) for m in ARMS}
    evidence = []
    for k, j, rev in src.ordered(plan["stitches"]):
        c, med = bank[k]
        if not c:
            continue
        edge = edges[k]
        kind, _, t, length = gold[1][edge[0]][2]
        if kind != ("ease" if c < 3 else "gather"):
            raise ValueError("Bad kind")
        choices = reader.predict(k, c, med[c], length)
        evidence.append([j, edge, length])
        for m, v in {**choices, kind: t, "both": t}.items():
            commands[m][j] = src.model.image.emit(c, v, rev)
    score = {}
    target = rings(gold, False)
    for m, ops in commands.items():
        for j, op in enumerate(ops):
            if op and op[:2] != plan["operations"][j][:2]:
                raise ValueError("Side changed")
        if m in ARMS[:4]:
            prev.check_commands(plan, ops, reader.values, True)
        q = match(rings(annotated(cap.grade.layout(plan), ops=ops), False), target)
        if q < 3:
            raise ValueError("Direction changed")
        score[m] = int(q == 4)
    if score["original"] != old["amount"] or score["both"] != 1:
        raise ValueError("Control drift")
    return score, {"commands": commands, "alignment": evidence}


def rows(features, root, paired, refs, ids):
    ar = src.beam.src.archive
    grades = ar(root, prev.STUDY, prev.protocol(features, paired, refs), PRIOR)
    plans = ar(
        root,
        src.reader.source.STUDY,
        src.reader.source.protocol(features, paired),
        src.reader.PRED,
    )
    fixed = ar(
        root, src.reader.STUDY, src.reader.protocol(features, paired), src.ORIGINAL
    )
    bank, values = src.oracle.catalog(paired)
    reader = Reader(src.training(paired, bank)[0], values)
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = grades, plans, fixed
        a, b, c = [checked(*v, i) for v in archives]
        if a["input"][1:3] != [plans[1][f], fixed[1][f]]:
            raise ValueError("Archive mismatch")
        choices = src.reader.unpack(c["entries"], bank)
        ref = truth[i - 1]
        gold = annotated(
            cap.old.structure(json.loads(ref["geometry_text"])),
            truth=cap.old.expected(*cap.old.reference(ref)),
        )
        scores = {}
        proofs = {}
        for p in src.PLANS:
            plan = prev.prev.prior.first(b["proposals"][p])
            scores[p], proofs[p] = evaluate(
                plan, a["scores"][p]["original"], gold, choices, reader
            )
        yield {
            "rank": i,
            "input": [x[1][f] for x in archives],
            "scores": scores,
            "proofs": proofs,
            **{k: a[k] for k in ("group", "novel", "unseen")},
        }


def gate(a, b):
    go = (
        a["receiver"] >= a["original"] + 5
        and a["receiver"] > max(a["frequency"], a["rotated"])
        and b["receiver"] >= b["original"]
    )
    d = a["gather"] - a["ease"]
    e = b["gather"] - b["ease"]
    return {
        "advance": int(go),
        "priority": ("gather" if d > 0 else "ease")
        if abs(d) >= 5 and d * e > 0
        else "none",
    }


def tables(result):
    rows_out = []
    pairs = []
    results = {}
    for tag, n in prev.prev.prior.prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        for p in src.PLANS:
            h = {"subset": tag, "plan": p, "n": n}
            v = [r["scores"][p] for r in part]
            sums = {m: sum(z[m] for z in v) for m in ARMS}
            if tag == "all":
                results[p] = sums
            rows_out.append({**h, **sums})
            tests = [(m, "original") for m in ARMS[1:]] + [
                ("receiver", "frequency"),
                ("receiver", "rotated"),
                ("gather", "ease"),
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
        "receiver_intervention.csv": rows_out,
        "receiver_intervention_pairs.csv": pairs,
        "receiver_intervention_gate.csv": [gate(*(results[p] for p in src.PLANS))],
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
