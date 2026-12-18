"""Construct closed replacement contours from predicted conditions at the retained edge."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from audit_swap_contacts import origin
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_stitch_address_table import load
from grade_contact_swap import EXEC, PRED
from paired_program_peers import archive, canonical
from predict_stitch_program import digest
from project_stitch_addresses import draw
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from trace_paired_policy_disagreement import operations

from sewable.gen.stitch_program import compact

PLAN = Path("docs/contact-contours.md")
MODES = ("equal", "length", "emitted")
BUDGET = 25.0


def target(op, first, current, fixed):
    if op[0] == "seam_equal":
        return fixed
    if op[0] == "gather":
        return fixed * op[3] if first else fixed / op[3]
    if op[0] != "ease":
        raise ValueError("Unknown request")
    limit = 1 + op[3]
    return (
        min(max(current, fixed), fixed * limit)
        if first
        else max(min(current, fixed), fixed / limit)
    )


def transport(edge, u, v):
    # Complex division gives the similarity carrying the input chord onto the output.
    if edge[0] == "line":
        return edge
    z = complex(*v) / complex(*u)
    if edge[0] == "arc" and len(edge) == 2:
        return ["arc", float(edge[1]) * abs(z)]
    if edge[0] not in ("quad", "cubic"):
        raise ValueError("Unsupported curve")
    controls = [complex(*map(float, c)) * z for c in edge[1:]]
    return [edge[0], *[[c.real, c.imag] for c in controls]]


def fit_ring(v, ends, ratios):
    d = np.zeros((len(ends), len(v)))
    for k, (i, j) in enumerate(ends):
        d[k, i] -= 1
        d[k, j] += 1
    u = d @ v
    b = np.array([ratios.get(i, 1) - 1 for i in range(len(d))])[:, None] * u
    w = np.array([1 if i in ratios else 0.2 for i in range(len(d))])
    step = np.linalg.solve((d.T * w) @ d + 0.02 * np.eye(len(v)), (d.T * w) @ b)
    peak = float(np.abs(step).sum(axis=1).max())
    if peak < 1e-8:
        return v, 0
    step *= min(1.0, BUDGET / peak)
    for k in range(9):
        out = v + step / (2**k)
        if np.all((u * (d @ out)).sum(axis=1) > 1e-9):
            return out, k
    return v, 9


def reshape(text, p, new, ops):
    factors = {}
    for op in ops:
        if origin(op, new) != "crossing":
            continue
        first = op[1][0] in new
        a, b = op[1:3] if first else op[2:0:-1]
        current, fixed = (p.edge(tuple(x)).length() for x in (a, b))
        ratio = target(op, first, current, fixed) / current if current > 1e-9 else 1.0
        factors.setdefault(a[0], {})[a[1]] = ratio
    obj = json.loads(text)
    halves = {}
    for panel in obj["panels"]:
        name = panel["name"]
        if name not in factors:
            continue
        ref = p.panels[name]
        v = ref.vertices
        if not np.array_equal(v, np.asarray(panel["verts"], float)):
            raise ValueError("Different coordinates")
        out, halves[name] = fit_ring(v, ref.endpoints, factors[name])
        if np.array_equal(v, out):
            continue
        panel["verts"] = out.tolist()
        panel["edges"] = [
            transport(e, v[j] - v[i], out[j] - out[i])
            for e, (i, j) in zip(panel["edges"], ref.endpoints, strict=True)
        ]
    return compact(obj), halves


def construct(entry, item, table):
    text = entry["text"]
    p, mixed, _ = parse_output(text, "program")
    new = set(entry["new"])

    def cross(ops):
        return canonical([op for op in ops if origin(op, new) == "crossing"])

    requests = {m: operations(item, m) for m in (*MODES, "procedure")}
    if mixed != requests["emitted"] or cross(mixed) != cross(requests["procedure"]):
        raise ValueError("Incoming requests changed")
    cache = {compact(json.loads(text)): "free"}
    owners = {}
    results = {}
    halves = {}
    for m in MODES:
        raw, halves[m] = reshape(text, p, new, requests[m])
        owners[m] = cache.setdefault(raw, m)
        if owners[m] != m:
            continue
        result = draw(raw, "program", table)
        movement = None
        if "invalid" not in result:
            q, _, _ = parse_output(raw, "program")
            movement = displacement(p, q)
            if movement > BUDGET + 1e-7:
                raise ValueError("Construction cap")
            for k, expected in requests.items():
                r = result["variants"][k]
                r = result["variants"][r.get("owner", k)]
                if compact(r.get("operations")) != compact(expected):
                    raise ValueError("Instruction drift")
        results[m] = {"text": raw, "motion": movement, "draw": result}
    return {"owners": owners, "results": results, "halves": halves}


def one(task):
    i, src, ex, sig = task
    name = f"case_{i:03d}.json"
    p = checked(src, {name: sig[0]}, i)["hosts"]["program"]
    e = checked(ex, {name: sig[1]}, i)
    key = p["choices"]["free"]
    owner = e["owners"]["free"]
    if e["input"] != sig[0] or (key == "host") != (owner == "host"):
        raise ValueError("Selection changed")
    body = (
        construct(p["edits"][key], e["draws"][owner], TABLE)
        if key != "host"
        else {"owners": dict.fromkeys(MODES, "free"), "results": {}, "halves": {}}
    )
    return {"input": sig, **body}


def run(data, fit, root, first):
    global TABLE
    src = root / "contact_swap"
    ex = root / "contact_execute"
    meta, pf = inputs(src, "all", "plan_contact_swap")
    old, ef = inputs(ex, "all", "execute_contact_swap")
    if (
        digest(src / "all/done.json") != PRED
        or digest(ex / "all/done.json") != EXEC
        or meta["lookup"] != digest(fit / "all/done.json")
        or old["input"] != PRED
    ):
        raise ValueError("Changed source")
    TABLE = load(data, fit, "all")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "sources": [PRED, EXEC],
        "helpers": {
            **old["helpers"],
            **signature(
                (
                    "execute_contact_swap",
                    "audit_swap_contacts",
                    "trace_paired_policy_disagreement",
                    "grade_contact_swap",
                    "project_stitch_addresses",
                    "paired_program_peers",
                    "solve_local_seam_graph",
                    "score_coupled_images",
                    "score_stitch_program",
                    "compare_vertex_transfer",
                    "draw_port_stream",
                )
            ),
        },
    }
    tasks = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        tasks.append((i, src, ex, [pf[name], ef[name]]))
    with ProcessPoolExecutor(max_workers=2) as pool:
        stream = pool.map(one, tasks)

        def evaluate(i, name):
            r = next(stream)
            if r["input"] != [pf[name], ef[name]]:
                raise ValueError("Task order")
            return r

        rows = archive(root / "contact_contours", stamp, first, evaluate)
    print(len(rows), "inputs", sum(len(r["results"]) for r in rows), "new contours")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "fit", "root"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
