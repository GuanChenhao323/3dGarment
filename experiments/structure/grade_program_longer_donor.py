"""Grade a direction-only change on the sealed Program development attempts."""

import argparse
import json
from pathlib import Path

import grade_exempt_seams as g
from predict_stitch_program import digest, read
from score_rule_recovery import expected, score

from experiments.structure import program_channel_evidence as audit
from experiments.structure import program_longer_donor as draw
from sewable.gen.stitch_program import compact

require = audit.require
old = audit.old
PLAN = "701c92e42aba8ee94e2dcd15039fd51e8362d588359e321e7892ad946a1efeb2"
LABEL = "e8ea8fca8f207e314cf606906c2e86df4a83d5a03d1b05fe0a9c35276495823d"
STUDY = "grade_program_longer_donor"
FIELDS = (
    *g.METRICS,
    *g.STATUS,
    "complete",
    "matched",
    "kind",
    "side",
    "correct",
    "full_rule",
    "own",
    "joint",
)
TRACK = ("verified", "joint", "t2", "t1_fail", "full_rule", "side", "iou_ppm", "f1_ppm")


def assess(text, item, pred, prior, ref, repeat):
    original = prior["results"][audit.KEY]
    base = {k: original[k] for k in FIELDS}
    state = pred["state"]
    n = {k: pred[k] for k in ("ease", "gather", "ties")}
    flips = n["ease"] + n["gather"]
    require(bool(original["generation_rejected"]) == (state == "generation_rejected"))
    require(bool(flips) == (state in ("changed", "solver_failed")))
    if repeat:
        require(draw.project(text, item) == pred)
    if not flips and not repeat:
        require(state in ("same", "generation_rejected"))
        return base, base, 0, 0
    p, plans, _, _ = draw.base.setup(text, item)
    orig = plans["emitted"]
    ops = orig["operations"]
    new, counts = draw.orient(ops, lambda key: p.edge(tuple(key)).length())
    require(counts == n and (not flips or new == pred["operations"]))
    gt, graph = g.reference(ref)
    mapping, info = g.intent_transfer(p, gt, graph)
    links = info["per_stitch"]
    require(
        not info["n_declared"]
        and compact(links) == compact(prior["proof"]["program"]["initial"])
    )
    oracle = g.matched_ops(mapping)
    keys = {g.pair(s.a, s.b) for s in p.stitches}
    truth = expected(gt, graph)
    stitches = json.loads(text)["stitches"]
    complete = int(0 < len(keys) == len(oracle) == len(truth))
    require(base["matched"] == len(oracle) and base["complete"] == complete)
    before = g.checks(p, mapping)

    def grade(v):
        q = g.restore(p, v)
        out = g.grade(q, gt, graph, mapping, links, oracle, keys, before, complete)
        cmd = v["operations"]
        h = score(truth, stitches, cmd, links)["all"]
        own = int(bool(cmd) and all(g.residual(q, x) <= 3 for x in cmd))
        out.update(
            full_rule=h["full_rule"],
            kind=h["kind"],
            side=h["side"],
            correct=h["three"],
            own=own,
            joint=own * h["full_rule"] * out["verified"],
            moved=int(v["motion"] > 1e-7),
            no_match=int(not oracle),
            generation_rejected=0,
            solver_failed=0,
            matched=len(oracle),
            complete=complete,
        )
        return out

    if repeat:
        require(grade(orig) == base)
    if not flips:
        return base, base, 0, 0
    changed = [(a, b) for a, b in zip(ops, new, strict=True) if a != b]
    require(len(changed) == flips)
    a, b = [
        score(truth, stitches, list(s), links)["all"]["side"]
        for s in zip(*changed, strict=True)
    ]
    require(a + b <= flips)
    if state == "solver_failed":
        return (
            base,
            dict(
                dict.fromkeys(FIELDS, 0),
                solver_failed=1,
                matched=len(oracle),
                complete=complete,
            ),
            a,
            b,
        )
    alt = grade(pred)
    require(alt["kind"] == base["kind"] and alt["side"] - base["side"] == b - a)
    return base, alt, a, b


def tables(rows):
    totals = []
    deltas = []
    for group in (*audit.GROUPS, "changed"):
        sub = (
            [r for r in rows if r["ease"] + r["gather"]]
            if group == "changed"
            else audit.scope(rows, group)
        )
        n = len(sub)
        common = dict(
            support=group,
            n=n,
            **{k: sum(r[k] for r in sub) for k in ("ease", "gather", "ties")},
        )
        for arm in ("emitted", "longer"):
            values = {k: sum(r[arm][k] for r in sub) for k in FIELDS}
            for k in ("iou_ppm", "f1_ppm"):
                values[k] = round(values[k] / n)
            totals.append(
                dict(
                    **common,
                    method=arm,
                    flip_hits=sum(r[arm + "_hits"] for r in sub),
                    **values,
                )
            )
        for k in TRACK:
            d = [r["longer"][k] - r["emitted"][k] for r in sub]
            deltas.append(
                {
                    "support": group,
                    "n": n,
                    "metric": k,
                    "increase": sum(x > 0 for x in d),
                    "decrease": sum(x < 0 for x in d),
                    "tie": d.count(0),
                    "net": sum(d),
                }
            )
    return {"longer_donor_scores.csv": totals, "longer_donor_changes.csv": deltas}


def run(root, data, val, inputs, grade, refs, published):
    draw.base.private(root)
    folder = root / draw.STUDY
    label = root / audit.STUDY / "all"
    idx = old.files(folder, PLAN)
    require(read(folder / "protocol.json") == draw.stamp())
    first = read(folder / "all/done.json")["first_changed"]
    require(
        digest(label / "done.json") == LABEL
        and digest(label / "cases.json")
        == read(label / "done.json")["files"]["cases.json"]
    )
    labels = read(label / "cases.json")
    audit.tables(labels)
    _, files, cases, texts = draw.base.source(data, val, inputs)
    source = old.paired.audit.VALID
    original = old.files(grade, source)
    stamp = read(grade / "protocol.json")
    require(
        stamp["refs"] == digest(refs)
        and stamp["draw"] == digest(inputs / "protocol.json")
        and stamp["metrics"] == digest(Path("sewable/eval/metrics.py"))
        and stamp["transfer"] == digest(Path("sewable/eval/sewability.py"))
    )
    truth = g.cohort(data, refs)
    rows = []
    require(len(labels) == len(idx) == len(cases) == 500 and first in range(1, 501))
    for i, (case, lab, text) in enumerate(zip(cases, labels, texts, strict=True), 1):
        name = f"case_{i:03d}.json"
        raw = draw.base.checked(inputs, files, i)
        item = raw["drawings"]["program"]
        proposed = old.item(folder, name, i, idx)
        prior = old.item(grade, name, i, original)
        ref = truth[i - 1]
        require(
            lab["rank"] == i
            and prior["input"] == proposed["input"] == files[name]
            and raw["design"] == case["design_id"] == ref["design_id"]
            and case["garment_id"] == ref["garment_id"]
        )
        pred = proposed["prediction"]
        a, b, x, y = assess(
            text, item, pred, prior, ref, i == first or lab["family"] != "others"
        )
        require(a["verified"] == lab["original"] and a["joint"] == lab["joint"])
        rows.append(
            dict(
                rank=i,
                family=lab["family"],
                emitted=a,
                longer=b,
                emitted_hits=x,
                longer_hits=y,
                **{k: pred[k] for k in ("ease", "gather", "ties", "state")},
            )
        )
        if i == 8 or i % 100 == 0:
            print("graded", i, flush=True)
    require(next(r["rank"] for r in rows if r["state"] == "changed") == first)
    audit.write(
        root / STUDY,
        rows,
        tables(rows),
        [
            digest(Path(__file__)),
            digest(Path(audit.__file__)),
            draw.signature(
                (
                    "grade_exempt_seams",
                    "score_rule_recovery",
                    "rematch_coupled_images",
                    "score_stitch_program",
                )
            ),
            source,
            PLAN,
            LABEL,
        ],
        published,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "val", "inputs", "grade", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
