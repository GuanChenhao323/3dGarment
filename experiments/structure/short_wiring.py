"""Reduce commanded motion before rematching. Reuse every outside-screen case."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort, displacement
from score_stitch_program import parse_output
from solve_local_seam_graph import residual

from experiments.structure import inverse_limits as prior
from sewable.gen.stitch_program import compact
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

old = prior.old
base = prior.base
s = prior.s
STUDY = prior.STUDY + "/short"
SPEC = Path("docs/short-wiring.md")
FULL = "56de4e11d9dc33b4e6682383e208b82fb6292813b17621b63ea2fdf56e7345d3"
ARMS = ("original", "short", "boundary", "short_boundary")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prior": prior.protocol(features, paired, refs),
        "receipt": FULL,
    }


def first_hit(hi, accept):
    if not accept(hi):
        return hi
    if accept(0.0):
        return 0.0
    lo = 0.0
    for _ in range(30):
        mid = (lo + hi) * 0.5
        if accept(mid):
            hi = mid
        else:
            lo = mid
    return hi


def select(costs):
    return min(
        (k for k in ARMS if costs[k] is not None), key=costs.get, default="original"
    )


def propose(p, ops, original):
    initial = old.failures(p)
    candidates = {}
    costs = {}
    for label, sol in (
        ("original", original),
        ("boundary", old.attempt(p, ops, True, False)),
    ):
        if sol["status"] != "ok":
            for k in (label, "short" if label == "original" else "short_boundary"):
                candidates[k] = sol
                costs[k] = None
            continue
        step = sol["step"]

        def drawing(t, step=step):
            return restore(p, step["solution"], t)

        def fits(t, drawing=drawing):
            q = drawing(t)
            return all(residual(q, op) <= 3 for op in ops)

        hi = step["factor"]
        for k, t in (
            (label, hi),
            ("short" if label == "original" else "short_boundary", first_hit(hi, fits)),
        ):
            q = drawing(t)
            if (
                _degenerate_edges(q, SolverConfig().min_edge_mm, p)
                or old.failures(q) - initial
            ):
                t = hi
                q = drawing(t)
            candidates[k] = {"status": "ok", "step": {**step, "factor": t}}
            costs[k] = displacement(p, q) if fits(t) and not old.failures(q) else None
    return candidates, select(costs)


def evaluate(entry, r, ref):
    obj = prior.model.rewired(entry["drawing"]["geometry"], r["wires"])
    p = parse_output(compact(obj), "geometry")[0]
    trace = old.as_trace(r["detail"]["initial"])
    ops = old.declarations(p, trace["oracle"])
    sol, choice = propose(p, ops, r["detail"]["declared"]["solution"])
    ctx = old.mapping_of(p, ref, trace)
    start, tr, _ = old.initial(
        {"status": "ok", "geometry": obj}, *old.reference(ref), None
    )
    # JSON archives turn the in-memory endpoint tuples into lists.
    if json.loads(compact(tr)) != r["detail"]["initial"]:
        raise ValueError("Reference drift")
    issues = old.failures(p)
    scores = {}
    proofs = {}
    for k, ev in sol.items():
        z, _q, proof = old.geometry(p, ctx, trace, start, issues, ev, 0)
        scores[k] = {t: z[t] for t in prior.model.FIELDS}
        proofs[k] = proof
    if scores["original"] != r["scores"]["declared"]:
        raise ValueError("Replay drift")
    return {"scores": scores, "choice": choice, "proof": proofs, "solutions": sol}


def rows(features, root, paired, refs, ids):
    src = s.sources(features, root, paired)
    paths = []
    for name, h, stamp in [
        (prior.STUDY, FULL, prior.protocol(features, paired, refs)),
        (prior.model.STUDY, prior.FULL, prior.model.protocol(features, paired, refs)),
    ]:
        v = s.verify(root / name, h)
        if read(v[0] / "protocol.json") != stamp:
            raise ValueError("Source drift")
        paths.append(v)
    truth = cohort(paired, refs)
    for i in ids:
        a, r = [checked(*v, i) for v in paths]
        key = f"case_{i:03d}.json"
        if a["input"][0] != paths[1][1][key]:
            raise ValueError("Wrong limit")
        data = {}
        if a["limits"]:
            orig = r["scores"]["declared"]
            if a["limits"]["details"]["reason"] == "screen":
                _, entry, _, proof, _ = s.case(src, i)
                if r["input"][1:] != proof:
                    raise ValueError("Wrong drawing")
                data = evaluate(entry, r, truth[i - 1])
            else:
                data = {"choice": "original", "scores": dict.fromkeys(ARMS, orig)}
        yield {
            "rank": i,
            "input": [v[1][key] for v in paths],
            "active": "solutions" in data,
            **data,
        }


def tables(result):
    out = []
    for tag, n in (("all", 110), ("inside", 11)):
        rows = [r for r in result if r.get("scores") and (tag == "all" or r["active"])]
        if len(rows) != n:
            raise ValueError("Wrong screen")
        for arm in (*ARMS, "chosen"):
            oldrows = [r["scores"]["original"] for r in rows]
            v = [r["scores"][r["choice"] if arm == "chosen" else arm] for r in rows]
            out.append(
                {
                    "scope": tag,
                    "method": arm,
                    "n": n,
                    **{k: sum(z[k] for z in v) for k in prior.model.FIELDS},
                    "any_lost": sum(z["lost"] > 0 for z in v),
                    "any_reassigned": sum(z["reassigned"] > 0 for z in v),
                    "gain": sum(
                        z["verified"] > b["verified"]
                        for z, b in zip(v, oldrows, strict=True)
                    ),
                    "loss": sum(
                        z["verified"] < b["verified"]
                        for z, b in zip(v, oldrows, strict=True)
                    ),
                    "union": sum(
                        any(z["verified"] for z in r["scores"].values()) for r in rows
                    ),
                }
            )
    return {"short_wiring.csv": out}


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
    if not result:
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
