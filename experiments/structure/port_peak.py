"""Use the smallest peak movement with uniform or ease-specific limits."""

import argparse
from collections import Counter
from pathlib import Path

import assignment_ease as lp
import numpy as np
import torch
from direct_gather_mode import finish
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import port_contraction as original
from sewable.gen.stitch_program import compact, expand

base = original.base
source = original.source
inputs = original.inputs
STUDY = source.policy.STUDY + "_peak"
SPEC = Path("docs/port-peak.md")
METHODS = ("uniform", "reserve")


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "lp": digest(Path(lp.__file__)),
        "parent": original.protocol(features, paired),
    }


def peak(step):
    if not step["factor"]:
        return 0.0
    return float(
        max(
            abs(np.array(d["shift"])).sum(axis=1).max()
            for d in step["solution"]["panels"].values()
        )
        * step["factor"]
    )


def replan(p, ops, prior, m):
    before = peak(prior["step"])
    try:
        revised, reason, minimum = lp.propose(
            p, ops, "plain" if m == "uniform" else "reserve", prior
        )
    except (RuntimeError, ArithmeticError, np.linalg.LinAlgError):
        return {"status": "fallback_solver"}
    if reason:
        return {"status": "fallback_" + reason}
    step = revised["step"]
    after = peak(step)
    if after > 10.00001 or after > minimum + 0.00002:
        raise ValueError("Uncertified bound")
    if max(before, after) < 1e-8 or compact(step) == compact(prior["step"]):
        return {"status": "fixed"}
    return {
        "status": "replanned",
        "step": step,
        "before_um": round(1000 * before),
        "after_um": round(1000 * after),
        "minimum": minimum,
    }


def rows(features, root, paired, ids):
    src = source.archives(features, root, paired)
    for i in ids:
        chain, obj, codes, sol, d = inputs(src, i)
        p = source.policy.parse_output(compact(obj), "geometry")[0]
        steps = {}
        for arm in ("program", "equal"):
            keep = d[arm]["take"]["complete"]
            r = codes if arm == "program" else [0] * len(codes)
            if source.policy.choose(p, obj, r, sol[arm]) != d[arm]:
                raise ValueError("Acceptance drift")
            ops = sorted(expand(obj, r), key=lambda op: sorted(op[1:3]))
            first = (
                replan(p, ops, sol[arm], "uniform") if keep else {"status": "declined"}
            )
            second = (
                replan(p, ops, sol[arm], "reserve")
                if keep and any(op[0] == "ease" for op in ops)
                else first
            )
            steps[arm] = {"uniform": first, "reserve": second}
        yield {"rank": i, "input": chain, "steps": steps}


def run(features, root, paired, first, published):
    private(root)
    torch.set_num_threads(1)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if first and not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    if not first:
        base.check(out, "first")
    part = "first" if first else "all"
    if published:
        base.check(out, part)
    ids = PILOT if first else range(1, 501)
    files = {}
    totals = Counter()
    for i, r in zip(ids, rows(features, root, paired, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        obj = {**r, "source": digest(out / "protocol.json")}
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Different choice")
        else:
            record_json(f, obj)
        totals.update(
            {
                arm + "_" + m + "_" + v["status"]: 1
                for arm, d in r["steps"].items()
                for m, v in d.items()
            }
        )
        files[f.name] = digest(f)
        if i % 100 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, files)
    print(dict(totals), flush=True)
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
