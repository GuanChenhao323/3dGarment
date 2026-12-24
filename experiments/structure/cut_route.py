"""Choose a complete predicted drawing by its cut geometry, without reference data."""

import argparse
from pathlib import Path

from guard_cut_geometry import failures
from predict_receiver import solve

from experiments.structure import audit_novel_counts as old
from experiments.structure import blind_radius as src
from experiments.structure import draw_novel_counts as model
from sewable.check import t1_cut
from sewable.check.config import CheckConfig

SPEC = Path("docs/cut-route.md")
STUDY = "cut_route"
ARCHIVES = {
    src.STUDY: "e26c3d2fe7a7a96c026258845f7b28b35a1943c54500df8a68c976e9b528bdde",
    **src.ARCHIVES,
}
POLICIES = ("pre_early", "pre_late", "post_early", "post_wide")
STAGES = ("neutral", "conditioned", "early", "late", "wide")


def priorities(left, right, bad_left, bad_right):
    if bool(bad_left) == bool(bad_right):
        return left, right
    clean = right if bad_left else left
    return clean, clean


def drafts(conditioned, neutral):
    a, b = src.geometry(conditioned), src.geometry(neutral)
    if (
        a is None
        or b is None
        or conditioned["geometry"]["stitches"] != neutral["geometry"]["stitches"]
    ):
        raise ValueError("Need two complete drafts with identical stitch operands")
    src.motion.peak(a, b)
    return a, b, failures(a), failures(b)


def project_once(conditioned, neutral, rules, *, prefer_early=True):
    """One projection, both proposals from the same image. No solved candidates needed."""
    _, _, e, n = drafts(conditioned, neutral)
    key = priorities("early", "late", e, n)[0 if prefer_early else 1]
    d = conditioned if key == "early" else neutral
    return key, solve(d, {"selected": rules})["selected"]


def final_issues(p, sol, before, check_all):
    if sol["status"] != "ok":
        raise ValueError("Unexpected missing solution in the frozen study")
    # The frozen solver rejects any new T1 signature. Independently check every
    # panel on the pilot, then every previously failing panel on the full run.
    # The grade join separately verifies the final boolean for every design.
    if not before and not check_all:
        return before
    q = src.solver.restore(p, **sol["step"])
    after = failures(q, None if check_all else {k[0] for k in before})
    if after - before:
        raise ValueError("Introduced cut failure")
    return after


def encode(issues):
    return [list(k) for k in sorted(issues.elements(), key=repr)]


def evaluate(items, sig, pilot):
    blind, draw, n, dec = items
    if blind["input"] != sig[1:] or n["input"]["draw"] != sig[1]:
        raise ValueError("Wrong source")
    x = draw["drawings"][draw["owners"]["joint"]]
    a = x["entries"]["separate"]
    e = a["drawing"]
    d = x["free"]["drawing"]
    rules = a["rules"]
    if (
        rules != dec["base"]
        or rules != n["rules"]["separate"]
        or blind["decl"] != src.pred.attach(rules, dec["interval"])
    ):
        raise ValueError("Changed policy")
    y, p, ey, ep = drafts(e, d)
    pre = priorities("early", "late", ey, ep)
    solutions = {
        "early": a["solution"],
        "late": n["solutions"]["separate"],
        "wide": blind["solutions"]["wide"],
    }
    if pilot:
        for name, dr in (("early", e), ("late", d)):
            if solve(dr, {"selected": rules})["selected"] != solutions[name]:
                raise ValueError("Failed single-solve replay")
        for j in range(2):
            key, sol = project_once(e, d, rules, prefer_early=j == 0)
            if key != pre[j] or sol != solutions[key]:
                raise ValueError("Different live decision")
    errors = {"neutral": ep, "conditioned": ey}
    for k, sol in solutions.items():
        b, u = (y, ey) if k == "early" else (p, ep)
        errors[k] = final_issues(b, sol, u, pilot)
    post = priorities("early", "wide", errors["early"], errors["wide"])
    return {
        "choices": dict(zip(POLICIES, (*pre, *post), strict=True)),
        "errors": {k: encode(v) for k, v in errors.items()},
    }


def tables(rows):
    totals = []
    for s in STAGES:
        items = [r["errors"][s] for r in rows]
        totals.append(
            {
                "stage": s,
                "n": len(items),
                "fail": sum(bool(x) for x in items),
                "panels": sum(len({k[0] for k in x}) for x in items),
                "issues": sum(map(len, items)),
            }
        )
    return {"cut_route_stages.csv": totals}


def run(root, published, full):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "cut": old.digest(Path(t1_cut.__file__)),
        "config": repr(CheckConfig()),
        "projection": old.digest(Path(src.__file__)),
        "helpers": model.signature(
            (
                "free_boundary_lengths",
                "guard_cut_geometry",
                "free_pair_readout",
                "predict_receiver",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Source drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(d, f, i) for d, f in arc]
            z = evaluate(items, sig, i <= 8)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)
        if not published and not full:
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--published", action="store_true")
    cli.add_argument("--full", action="store_true")
    run(**vars(cli.parse_args()))
