"""Account for correct requests that miss after moving a generated pattern."""

import argparse
from pathlib import Path

from audit_contrast_transfer import trace
from audit_gather_conflicts import merge
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from minimum_seam_radius import isolated
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from probe_free_boundary import radius
from probe_gather_contrast import ARMS
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups

from sewable.gen.stitch_program import compact, expand
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

STAGES = ("reference", "pair", "predicted", "retained")
BLOCKS = (
    "rotation_bound",
    "direction_bound",
    "closure",
    "pair",
    "predicted",
    "retained",
    "witness",
)
LIMIT = 10.00001


def attribution(a, b, target, pred):
    projection = a / pred - b
    drift = a * (1 / target - 1 / pred)
    if abs(projection + drift) <= 3:
        raise ValueError("Expected a loss")
    label = (
        ("both" if abs(drift) > 3 else "projection")
        if abs(projection) > 3
        else ("amount" if abs(drift) > 3 else "addition")
    )
    return {"cause": label, "projection": projection, "amount": drift}


def diagnose(p, initial, t, op, keep, actual):
    loose, fixed = isolated(p, [t])
    proof = {}
    constraints = []
    previous = 0
    for name, extra in zip(STAGES, ([t], [op], keep, actual), strict=True):
        constraints = merge(constraints, extra)
        solution = radius(p, constraints, True)
        value = solution["radius"] if solution is not None else float("inf")
        if previous - value > 1e-5:
            raise ValueError("Nonmonotone minimum")
        previous = value
        proof[name] = solution
        if value > LIMIT:
            if name == "reference":
                name = (
                    "rotation_bound"
                    if loose
                    else "direction_bound"
                    if fixed
                    else "closure"
                )
            return {"block": name, "proof": proof, "clean": 0, "strict": 0}
        if fixed:
            raise ValueError("Invalid length bound")
    q = restore(p, solution)
    clean = not (
        failures(q) - initial or _degenerate_edges(q, SolverConfig().min_edge_mm, p)
    )
    return {
        "block": "witness",
        "proof": proof,
        "clean": int(clean),
        "strict": int(clean and all(residual(q, x) <= 3 for x in constraints)),
    }


def case(base, old, src, score, audit):
    obs = trace(base, old, src, score)
    if obs != audit["obs"]:
        raise ValueError("Changed observations")
    result = {}
    entry = base["independent"]
    for m in ARMS:
        drops = [x for x in obs[m] if x[1] and not x[3]]
        result[m] = {
            "eligible": len(obs[m]),
            "requested": sum(x[1] for x in obs[m]),
            "drops": [],
        }
        if not drops:
            continue
        obj = entry["drawing"]["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
        ev = (entry if m == "independent" else src)["solutions"][m]
        q = restore(p, **ev["step"])
        truth = old["proof"]["independent"]["initial"]["ops"]
        pred = expand(obj, (base if m == "independent" else src)["rules"][m])
        lookup = {pair(*v[1:3]): v for v in pred}
        keep = [v for v in pred if residual(q, v) <= 3]
        actual = [v for v in truth if residual(q, v) <= 3]
        initial = failures(p)
        for i, _, err, _, raw in drops:
            t = truth[i]
            op = lookup[pair(*t[1:3])]
            a, b = [q.edge(tuple(k)).length() for k in t[1:3]]
            parts = attribution(a, b, t[3], op[3])
            if abs(abs(parts["amount"] + parts["projection"]) - residual(q, t)) > 1e-7:
                raise ValueError("Wrong sign")
            result[m]["drops"].append(
                {
                    "slot": i,
                    "raw_hit": raw,
                    "initial_um": err,
                    "factor": ev["step"]["factor"],
                    **parts,
                    **diagnose(p, initial, t, op, keep, actual),
                }
            )
    return result


def summarize(rows):
    counts = []
    cells = []
    for support, g in groups(rows):
        for m in ARMS:
            designs = [v["result"][m] for v in g]
            lost = [x for v in designs for x in v["drops"]]
            row = {"support": support, "n": len(g), "method": m}
            parts = {k: sum(x["block"] == k for x in lost) for k in BLOCKS}
            if sum(parts.values()) != len(lost):
                raise ValueError("Missing category")
            counts.append(
                {
                    **row,
                    "eligible": sum(x["eligible"] for x in designs),
                    "requested": sum(x["requested"] for x in designs),
                    "lost": len(lost),
                    "designs": sum(bool(x["drops"]) for x in designs),
                    "raw_hits": sum(x["raw_hit"] for x in lost),
                    "reduced_step": sum(x["factor"] < 1 for x in lost),
                    **parts,
                    "clean": sum(x["clean"] for x in lost),
                    "strict": sum(x["strict"] for x in lost),
                }
            )
            for k in ("projection", "addition", "amount", "both"):
                sub = [x for x in lost if x["cause"] == k]
                cells.append(
                    {
                        **row,
                        "scope": k,
                        "lost": len(sub),
                        **{b: sum(x["block"] == b for x in sub) for b in BLOCKS},
                    }
                )
    if len(rows) == 500 and [
        (r["eligible"], r["requested"], r["lost"]) for r in counts[:4]
    ] != [(711, 122, 40), (711, 127, 43), (711, 139, 46), (711, 130, 39)]:
        raise ValueError("Different losses")
    return {"summary.csv": counts, "cross.csv": cells}


def run(base, baseline, pred, grade, audit, out, first):
    part = "first" if first else "all"
    _, bf = prior(base)
    _, gf = inputs(baseline, "all", "grade_receiver")
    _, pf = inputs(pred, part, "predict_gather_contrast")
    gm, sf = inputs(grade, part, "grade_gather_contrast")
    am, af = inputs(audit, part, "audit_contrast_transfer")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or gm["baseline"] != digest(baseline / "all/done.json")
        or gm["pred"] != digest(pred / "protocol.json")
        or am["grade"] != digest(grade / "protocol.json")
    ):
        raise ValueError("Changed inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_contrast_transfer",
                    "probe_free_boundary",
                    "minimum_seam_radius",
                    "free_boundary_lengths",
                    "audit_gather_conflicts",
                    "guard_cut_geometry",
                    "shared_lengths",
                    "seam_reach",
                )
            ),
            "audit": digest(audit / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "input": digest(audit / part / "done.json")},
    )
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        path = out / f"case_{i:03d}.json"
        key = path.name
        old = checked(baseline, gf, i)
        src = checked(pred, pf, i)
        score = checked(grade, sf, i)
        obs = checked(audit, af, i)
        if (
            not old["input"] == src["base"] == bf[key]
            or score["input"] != pf[key]
            or obs["input"] != sf[key]
            or obs["unseen"] != old["unseen"]
        ):
            raise ValueError("Wrong archive")
        meta = {"rank": i, "source": stamp, "input": af[key], "unseen": old["unseen"]}
        if not path.exists():
            result = case(checked(base, bf, i), old, src, score, obs)
            record_json(path, {**meta, "result": result})
        saved = read(path)
        if any(saved[k] != v for k, v in meta.items()):
            raise ValueError("Changed case")
        files[key] = digest(path)
        rows.append(saved)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "baseline", "pred", "grade", "audit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
