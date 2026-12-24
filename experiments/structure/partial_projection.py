"""Decide which projected endpoint positions to keep without reading target drawings."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import paired8_transfer as base
from paired_endpoint import PLAN, cohort, locked
from predict_stitch_program import collect, digest, read, record_json
from scipy.optimize import Bounds, LinearConstraint, milp
from solve_local_seam_graph import SolverConfig, _degenerate_edges, vertices

from experiments.structure import draw_novel_counts as writer
from sewable.check import runner

STUDY = "partial_projection"
SPEC = Path("docs/partial-projection.md")
ARMS = {"geometry": "procedure", "program": "emitted"}
MODES = ("component", "minimum")


def component(scopes, before, after):
    groups = []
    for j, s in enumerate(scopes):
        if not s:
            continue
        merged, links = set(s), {j}
        for v, f in groups.copy():
            if merged & v:
                groups.remove((v, f))
                merged.update(v)
                links.update(f)
        groups.append((merged, links))
    return set().union(*(v for v, f in groups if f <= after and f - before))


def minimum(cost, forbidden):
    if not forbidden:
        return set()
    keys = sorted(cost)
    mat = np.zeros((len(forbidden), len(keys)))
    low = []
    for row, pattern in zip(mat, forbidden, strict=True):
        # Require at least one different bit on this request's endpoints.
        for k, v in pattern.items():
            row[keys.index(k)] = 1 - 2 * v
        low.append(1 - sum(pattern.values()))
    res = milp(
        [cost[k] for k in keys],
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(mat, low, np.inf),
        options={"mip_rel_gap": 0.0},
    )
    if not res.success:
        raise RuntimeError(res.message)
    chosen = {k for k, x in zip(keys, res.x, strict=True) if x > 0.5}
    if any(all((k in chosen) == bit for k, bit in pat.items()) for pat in forbidden):
        raise ValueError("Invalid minimum")
    return chosen


def travel(p, q):
    return {
        (name, int(i)): float(
            np.linalg.norm(panel.vertices[i] - q.panels[name].vertices[i])
        )
        for name, panel in p.panels.items()
        for i in range(len(panel.vertices))
        if np.any(panel.vertices[i] != q.panels[name].vertices[i])
    }


def place(z, p, q, bits):
    for (name, i), b in bits.items():
        z.panels[name].vertices[i] = (q if b else p).panels[name].vertices[i]
    for name in sorted({k[0] for k in bits}):
        z.panels[name].sync_edges()


def restore(p, q, keep):
    z = p.copy()
    place(z, p, q, dict.fromkeys(keep, 1))
    if not base.displacement(p, z) <= 10.00001 or set(travel(p, z)) != keep:
        raise ValueError("Movement drift")
    return z


def veto(z, p):
    if _degenerate_edges(z, SolverConfig().min_edge_mm, p):
        return "short"
    levels = runner.check_pattern(z).to_json()["summary"]
    return next((k for k in ("T0", "T1") if levels[k]["status"] == "fail"), "")


def limits(p, q, ops, scopes, after):
    z = p.copy()
    bad = []
    for j in sorted(after):
        keys = sorted(scopes[j])
        if not keys:
            continue
        for values in product((0, 1), repeat=len(keys)):
            pat = dict(zip(keys, values, strict=True))
            place(z, p, q, pat)
            if not base.residual(z, ops[j]) <= 3:
                bad.append(pat)
    return bad


def errors(z, ops):
    y = np.array([base.residual(z, o) for o in ops])
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite seam")
    return y


def select(p, q, ops):
    if not ops:
        raise ValueError("No requests")
    cost = travel(p, q)
    a, b = errors(p, ops), errors(q, ops)
    before, after = [set(np.flatnonzero(x <= 3).tolist()) for x in (a, b)]
    scopes = [
        {(n, int(i)) for ref in op[1:3] for n, i in vertices(p, ref)} & cost.keys()
        for op in ops
    ]
    out = {
        "n": len(ops),
        "moved": len(cost),
        "before": len(before),
        "after": len(after),
        "travel": sum(cost.values()),
    }
    if len(after) == len(ops):
        plans = {key: set(cost) for key in MODES}
    else:
        plans = {
            "component": component(scopes, before, after),
            "minimum": minimum(cost, limits(p, q, ops, scopes, after)),
        }
    for name, keep in plans.items():
        kind = "projected" if keep == cost.keys() else "raw" if not keep else "mixed"
        z = restore(p, q, keep)
        e = errors(z, ops)
        if name == "component":
            for j, s in enumerate(scopes):
                if (
                    s & keep
                    and s - keep
                    or abs(e[j] - (b[j] if s <= keep else a[j])) > 1e-7
                ):
                    raise ValueError("Split component")
        elif any(e[j] > 3 for j in after):
            raise ValueError("Lost protected request")
        stop = veto(z, p) if kind == "mixed" else ""
        out[name] = {
            "choice": "raw" if stop else kind,
            "veto": stop,
            "selected": sorted(keep),
            "kept": 0 if stop else len(keep),
            "travel": 0 if stop else sum(cost[k] for k in sorted(keep)),
            "bad": np.flatnonzero((a if stop else e) > 3).tolist(),
        }
    return out


def apply(text, arm, item):
    if "invalid" in item:
        return None
    p = base.parse_output(text, arm)[0]
    return select(p, *base.reconstruct(p, item["variants"], ARMS[arm]))


def run(val, adr, root, published):
    base.private(root)
    seal = locked(val / "graded.json", base.DEVELOPMENT)
    plan = locked(val / "plan.json", PLAN)
    data = locked(val / "inputs.json", plan["inputs"])
    cohort(data, "val", 500)
    proof = locked(val / "grade/protocol.json", seal["protocol"])
    texts = {}
    for j, k in enumerate(ARMS):
        spec, t = collect(val, k, data)
        if (
            spec != proof[k]
            or sha256(base.compact(t).encode()).hexdigest() != proof["texts"][j]
        ):
            raise ValueError("Wrong generator")
        texts[k] = t
    draw = adr / "inputs/generated"
    script, h = base.SOURCES["draw8"]
    if digest(draw / "all/done.json") != h:
        raise ValueError("Different projection")
    _, idx = base.inputs(draw, "all", script)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "draw": h,
        "validation": base.DEVELOPMENT,
        "checker": digest(Path(runner.__file__)),
        "helpers": base.signature(
            (
                "paired8_transfer",
                "paired_endpoint",
                "predict_stitch_program",
                "grade_stitch_addresses",
                "solve_local_seam_graph",
                "score_stitch_program",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed experiment")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            r = base.archive(draw, idx, i)
            if r["design"] != data["cases"][i - 1]["design_id"]:
                raise ValueError("Wrong input")
            arms = {k: apply(texts[k][i - 1], k, r["drawings"][k]) for k in ARMS}
            rows.append({"rank": i, "input": idx[f"case_{i:03d}.json"], "arms": arms})
            if i % 25 == 0:
                print(i, flush=True)
        writer.save(out, part, rows, published)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
