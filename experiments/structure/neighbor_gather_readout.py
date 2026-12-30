"""Read each requested gather after solving only the other operation types."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_contour_amounts import addresses, load_fit
from predict_stitch_program import digest
from project_contour_amounts import FIT, choose, pair
from project_stitch_addresses import answers
from refine_generated_ease import original
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import solve_local

from experiments.structure import refine_gather_neighbors as parent

check = parent.check
store = parent.store
STUDY = "neighbor_gather_readout"
SPEC = Path("docs/neighbor-gather-readout.md")
METHODS = ("contour", "context", "reverse")


def queries(raw, new):
    reverse = [2 * x - y for x, y in zip(raw, new, strict=True)]
    return (new, [max(0, x) for x in reverse]), sum(x < 0 for x in reverse)


def predict(p, obj, ops, bank):
    contour = choose(p, obj, ops, bank)[0]["contour"]
    check([x[:3] for x in ops] == [x[:3] for x in contour])
    other = [x for x in contour if x[0] != "gather"]
    failed = 0
    try:
        q = solve_local(p, other) if other and len(other) < len(ops) else p
    except (RuntimeError, ArithmeticError, ValueError, np.linalg.LinAlgError):
        q = p
        failed = 1
    motion = displacement(p, q)
    check(motion <= 10.00001)
    lookup = {
        pair(u, v): (tuple(u), spec)
        for (u, v, _), spec in zip(obj["stitches"], addresses(obj), strict=True)
    }
    out = {k: [] for k in METHODS}
    changed = clipped = 0
    for op in contour:
        kind, a, b = op[:3]
        start, spec = lookup.pop(pair(a, b))
        out["contour"].append(op)
        if kind != "gather" or p is q:
            for k in METHODS[1:]:
                out[k].append(op)
            continue
        x, y = [[t.edge(tuple(e)).length() for e in (a, b)] for t in (p, q)]
        changed += int(x != y)
        cols, n = queries(x, y)
        clipped += n
        for k, dims in zip(METHODS[1:], cols, strict=True):
            value = bank.select(spec, kind, int(start != tuple(a)), *dims)[1][1]
            out[k].append([kind, a, b, value])
            if x == y:
                check(value == op[3])
    check(not lookup)
    return {
        "ops": out,
        "moved": changed,
        "gathers": len(ops) - len(other),
        "peak_um": round(1000 * motion),
        "failed": failed,
        "clipped": clipped,
    }


def run(root, val, adr, amount, full, published):
    store.old.private(root)
    cases, text, seal = answers(val.parent / "paired", val, False)
    path = adr / "inputs/generated"
    script, h = parent.SOURCES["draw8"]
    check(
        seal == parent.DEVELOPMENT
        and digest(path / "all/done.json") == h
        and digest(amount / "fit/all/done.json") == FIT
    )
    _, idx = inputs(path, "all", script)
    bank = load_fit(amount)
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "draw": h,
        "validation": seal,
        "bank": FIT,
        "archives": {},
        "modules": [digest(Path(k.__file__)) for k in (parent, store)],
        "helpers": signature(
            (
                "fit_contour_amounts",
                "project_contour_amounts",
                "project_stitch_addresses",
                "fit_stitch_address_table",
                "solve_local_seam_graph",
                "score_stitch_program",
                "score_coupled_images",
                "draw_port_stream",
                "compare_vertex_transfer",
                "refine_generated_ease",
            )
        ),
    }

    def make(i, items, sig):
        d = checked(path, idx, i)
        check(d["design"] == cases[i - 1]["design_id"])
        data = {}
        for k in parent.POLICIES:
            arm, m = k.split("_")
            item = d["drawings"][arm]
            if "invalid" in item:
                data[k] = None
                continue
            t = text[arm][i - 1]
            p = parse_output(t, arm)[0]
            s = original(item, None, m)
            check(s["status"] == "ok")
            data[k] = predict(p, json.loads(t), s["operations"], bank)
        return {"policies": data, "source_row": idx[f"case_{i:03d}.json"]}

    store.stage(root, STUDY, tag, full, published, make)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "val", "adr", "amount"):
        parser.add_argument(name, type=Path)
    for name in ("full", "published"):
        parser.add_argument("--" + name, action="store_true")
    run(**vars(parser.parse_args()))
