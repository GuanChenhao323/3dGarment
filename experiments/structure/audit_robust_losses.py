"""Audit the distance to the original thresholds on every lost Contour success."""

import argparse
from collections import Counter
from pathlib import Path

from experiments.structure import grade_robust_amount as grade
from experiments.structure.partial_residuals import recover

base = grade.base
pred = grade.pred
rule = grade.rule
SOURCE = "bc7f99b7bfc598ee093ee7a8bcdd20a5a66c0e96f1c7872b620d7a9df59cd118"


def gap(rows, ops):
    values = []
    for op in ops:
        kind, a, _, t, r = rows[rule.pair(*op[1:3])]
        if not rule.agreement(kind, t, r, op, a).get("side"):
            raise ValueError("Lost a role on a control success")
        if kind != "seam_equal":
            values.append(abs(op[3] - t) * r / (t + int(kind == "ease")))
    return max(values, default=0.0) - 3


def level(delta):
    if delta <= 0:
        raise ValueError("Expected a strict loss")
    if delta <= 1e-8:
        return "within_1e-8"
    if delta <= 0.01:
        return "within_0.01"
    return "above_0.01"


def loss(p, rows, ops, z, m):
    score = z["scores"][m]
    delta = gap(rows, ops)
    if (delta <= 0) != bool(score["full_rule"]):
        raise ValueError("Wrong command status")
    if delta > 0:
        return "instruction", level(delta)
    rec = z["runs"][score["owner"]]
    q, cmd = base.reconstruct(p, {"audit": rec["solution"]}, "audit")
    if cmd != ops:
        raise ValueError("Wrong owner")
    actual = max(base.residual(q, v[:4]) for v in rows.values()) - 3
    own = max(base.residual(q, v) for v in ops) - 3
    if (own <= 0) != bool(rec["own"]):
        raise ValueError("Wrong compliance")
    if actual > 0:
        return "reference_length", level(actual)
    if own > 0:
        return "own_length", level(own)
    return "other", "none"


def run(val, adr, refs, root):
    _, get, _, _, texts, truth = base.load_sources(val, adr, refs)
    stages = [
        (root / k, pred.prev.p.src.bind(root / k, h))
        for k, h in ((pred.STUDY, grade.SOURCE), (grade.STUDY, SOURCE))
    ]
    counts = Counter()
    for i in range(1, 501):
        draw, z = [base.archive(path, idx, i) for path, idx in stages]
        if z["input"][0] != stages[0][1][f"case_{i:03d}.json"]:
            raise ValueError("Wrong prediction")
        for arm in pred.ARMS:
            scores = z[arm]["scores"]
            for m in pred.METHODS[1:]:
                if scores[m]["joint"] > scores["contour"]["joint"]:
                    raise ValueError("Unexpected gain")
                if scores[m]["joint"] == scores["contour"]["joint"]:
                    continue
                _, history, sig = get(i)
                if sig["grade8"] != z["input"][1] or sig["draw8"] != draw["input"]:
                    raise ValueError("Wrong input")
                p = base.parse_output(texts[arm][i - 1], arm)[0]
                gt, decl = base.reference(truth[i - 1])
                rows = recover(
                    p, gt, rule.expected(gt, decl), history["proof"][arm]["initial"]
                )
                if gap(rows, draw[arm]["contour"]) > 0:
                    raise ValueError("Lost control")
                counts[(arm, m, *loss(p, rows, draw[arm][m], z[arm], m))] += 1
    print("arm,method,failure,excess_mm,count")
    for a in pred.ARMS:
        for m in pred.METHODS[1:]:
            if sum(n for k, n in counts.items() if k[:2] == (a, m)) != 2:
                raise ValueError("Loss count mismatch")
    for k, v in sorted(counts.items()):
        print(*k, v, sep=",")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
