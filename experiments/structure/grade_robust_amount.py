"""Score sealed amounts. Only execute when Joint has not already failed."""

import argparse
from pathlib import Path

from grade_stitch_addresses import assess
from paired_program_peers import solve
from predict_stitch_program import digest, read, record_json
from project_geometry_amounts import tighten

from experiments.structure import robust_amount as pred

base = pred.base
rule = pred.prev.rule
STUDY = "grade_robust_amount"
SOURCE = "d819aecfe8d1d640a9cac2dcc5b50a08fd4a7815c00532c3cd837f8d93028c4c"
COUNTS = ("correct", "full_rule", "joint", "solver_failed", "changed")


def execute(text, arm, item, target, p, ops, links):
    first = solve(p, ops)
    last, note = tighten(p, first)
    solution = last if last is not None else first
    if solution["status"] == "solver_failed":
        return {"solution": solution, "note": note, "joint": 0, "solver_failed": 1}
    variants = {}
    # The assessor checks equality and emitted commands in their original slots.
    # Supply the new solution only in the procedure slot.
    for name, v in item["variants"].items():
        variants[name] = item["variants"][v["owner"]] if "owner" in v else v
    variants["procedure"] = solution
    z, proof = assess(
        text, arm, {"variants": variants, "coverage": item["coverage"]}, target
    )
    row = z["procedure"]
    if (
        proof["initial"] != links
        or not row["full_rule"]
        or solution["operations"] != ops
    ):
        raise ValueError("Independent scoring mismatch")
    return {
        "solution": solution,
        "note": note,
        "joint": row["joint"],
        "solver_failed": 0,
        "proof": proof["post"],
        "verified": row["verified"],
        "own": row["own"],
    }


def case(text, arm, item, history, target, plan):
    old = history["results"][arm + "_" + pred.ARMS[arm]]
    if plan is None:
        if not old["generation_rejected"]:
            raise ValueError("Unexpected rejection")
        return {
            "scores": {k: dict.fromkeys(COUNTS, 0) for k in pred.METHODS},
            "runs": {},
        }
    p = base.parse_output(text, arm)[0]
    _, original = base.reconstruct(p, item["variants"], pred.ARMS[arm])
    labels = rule.expected(*target)
    links = history["proof"][arm]["initial"]
    stitches = [(s.a, s.b, s.flip) for s in p.stitches]
    scores = {}
    owners = {}
    runs = {}
    for m in pred.METHODS:
        ops = plan[m]
        if [x[:3] for x in original] != [x[:3] for x in ops]:
            raise ValueError("Role drift")
        z = rule.score(labels, stitches, ops, links)["all"]
        if (
            z["complete"] != old["complete"]
            or z["side"] != old["side"]
            or z["match"] != old["matched"]
        ):
            raise ValueError("Different match")
        s = scores[m] = {
            "correct": z["three"],
            "full_rule": z["full_rule"],
            "joint": 0,
            "solver_failed": 0,
            "changed": int(ops != plan["contour"]),
        }
        if z["full_rule"]:
            key = base.compact(ops)
            owner = owners.setdefault(key, m)
            if owner == m:
                runs[m] = execute(text, arm, item, target, p, ops, links)
            s.update(
                owner=owner,
                joint=runs[owner]["joint"],
                solver_failed=runs[owner]["solver_failed"],
            )
    return {"scores": scores, "runs": runs}


def compare(rows, arm, key, control):
    a, b = pred.METHODS[-1], control
    vals = [(s[a][key], s[b][key]) for s in rows]
    if any(x not in (0, 1) or y not in (0, 1) for x, y in vals):
        raise ValueError("Non-binary endpoint")
    return {
        "arm": arm,
        "key": key,
        "control": control,
        "n": len(vals),
        "gain": sum(x > y for x, y in vals),
        "loss": sum(x < y for x, y in vals),
        "both": sum(x * y for x, y in vals),
    }


def gate(pairs):
    if len(pairs) != 8:
        raise ValueError("Missing comparison")
    return int(
        all(
            x["gain"] - x["loss"] >= int(x["arm"] == "program" and x["key"] == "joint")
            for x in pairs
        )
    )


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    counts = []
    pairs = []
    for arm, control in (("program", (6585, 72, 68)), ("geometry", (6698, 75, 71))):
        scores = [x[arm]["scores"] for x in rows]
        for m in pred.METHODS:
            v = {k: sum(x[m][k] for x in scores) for k in COUNTS}
            if m == "contour" and tuple(v[k] for k in COUNTS[:3]) != control:
                raise ValueError(f"Contour mismatch {v}")
            counts.append(dict(arm=arm, method=m, n=500, **v))
        for k in ("full_rule", "joint"):
            for m in pred.METHODS[:2]:
                pairs.append(compare(scores, arm, k, m))
    return {
        "robust_amount_counts.csv": counts,
        "robust_amount_pairs.csv": pairs,
        "robust_amount_gate.csv": [{"advance": gate(pairs)}],
    }


def run(val, adr, refs, root, published):
    base.private(root)
    hashes, get, _, cases, texts, truth = base.load_sources(val, adr, refs)
    path = root / pred.STUDY
    idx = pred.prev.p.src.bind(path, SOURCE)
    stamp = {
        "spec": digest(pred.SPEC),
        "code": digest(Path(__file__)),
        "refs": digest(refs),
        "predictions": SOURCE,
        "sources": hashes,
        "dependencies": [digest(Path(m.__file__)) for m in (pred, base, rule)],
        "helpers": base.signature(
            (
                "paired_program_peers",
                "reserve_receiver_error",
                "project_geometry_amounts",
                "grade_stitch_addresses",
                "rematch_coupled_images",
                "score_stitch_program",
                "solve_local_seam_graph",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            plan = base.archive(path, idx, i)
            draw, history, sig = get(i)
            if (
                plan["input"] != sig["draw8"]
                or cases[i - 1]["design_id"] != truth[i - 1]["design_id"]
            ):
                raise ValueError("Unpaired")
            target = base.reference(truth[i - 1])
            result = {
                arm: case(
                    texts[arm][i - 1],
                    arm,
                    draw["drawings"][arm],
                    history,
                    target,
                    plan[arm],
                )
                for arm in pred.ARMS
            }
            rows.append(
                {
                    "rank": i,
                    "input": [idx[f"case_{i:03d}.json"], sig["grade8"]],
                    **result,
                }
            )
            if i % 50 == 0:
                print(i, flush=True)
        pred.prev.p.writer.save(
            out, part, rows, published, tables(rows) if n == 500 else None
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "refs", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
