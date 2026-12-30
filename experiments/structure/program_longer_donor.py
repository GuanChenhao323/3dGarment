"""Apply length-oriented donors to sealed 8B Program predictions, without targets."""

import argparse
import json
from pathlib import Path

import exempt_seams as base
import numpy as np
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import compact

SPEC = Path("docs/paired8-instruction-channels.md")
STUDY = "program_longer_donor"


def orient(ops, length):
    new = []
    counts = {"ease": 0, "gather": 0, "ties": 0}
    for op in ops:
        k, a, b = op[:3]
        if k == "seam_equal":
            new.append(op)
            continue
        if k not in ("ease", "gather") or len(op) != 4:
            raise ValueError("Unknown instruction")
        x, y = length(a), length(b)
        if not np.isfinite((x, y)).all() or min(x, y) < 0:
            raise ValueError("Invalid length")
        counts["ties"] += int(x == y)
        flip = x < y or (x == y and tuple(b) < tuple(a))
        counts[k] += int(flip)
        new.append([k, b, a, op[3]] if flip else op)
    if [base.pair(*x[1:3]) for x in new] != [base.pair(*x[1:3]) for x in ops]:
        raise ValueError("Address drift")
    return new, counts


def project(text, item):
    ready = base.setup(text, item)
    if ready is None:
        return {"state": "generation_rejected", "ease": 0, "gather": 0, "ties": 0}
    p, rows, _, _ = ready
    change, n = orient(
        rows["emitted"]["operations"], lambda key: p.edge(tuple(key)).length()
    )
    if not n["ease"] + n["gather"]:
        if change != rows["emitted"]["operations"]:
            raise ValueError("Unexpected edit")
        return {"state": "same", **n}
    try:
        q = base.solve_local(p, change)
        motion = base.displacement(p, q)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as e:
        return {"state": "solver_failed", "operations": change, "error": str(e), **n}
    if not 0 <= motion <= 10.00001:
        raise ValueError("Motion budget")
    return {
        "state": "changed",
        "operations": change,
        "motion": motion,
        "vertices": base.vertices(q),
        **n,
    }


def stamp():
    return {
        "inputs": base.DRAW,
        "generation": base.VALID,
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "exempt_seams",
                "solve_local_seam_graph",
                "score_stitch_program",
                "project_stitch_addresses",
            )
        ),
    }


def run(root, data, val, draw, first, published):
    base.private(root)
    _, idx, cases, texts = base.source(data, val, draw)
    d = root / STUDY
    if first and not published:
        d.mkdir(exist_ok=True)
        record_json(d / "protocol.json", stamp())
    if read(d / "protocol.json") != stamp() or len(cases) != 500:
        raise ValueError("Source mismatch")
    n = 8 if first else 500
    part = "first" if first else "all"
    pilot = None if first else read(d / "first/done.json")
    files = {}
    counts = {}
    first_changed = None
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        item = base.checked(draw, idx, i)["drawings"]["program"]
        pred = project(texts[i - 1], item)
        row = json.loads(compact({"rank": i, "input": idx[name], "prediction": pred}))
        path = d / name
        if not published and (first or i > 8):
            record_json(path, row)
        if read(path) != row:
            raise ValueError("Changed prediction")
        files[name] = digest(path)
        if not first and i <= 8 and files[name] != pilot["files"][name]:
            raise ValueError("Pilot mismatch")
        state = pred["state"]
        counts[state] = 1 + counts.get(state, 0)
        if state == "changed" and first_changed is None:
            if pred != project(texts[i - 1], item):
                raise ValueError("Cannot repeat first change")
            first_changed = i
    info = {
        "files": files,
        "source": digest(d / "protocol.json"),
        "first_changed": first_changed,
    }
    f = d / part / "done.json"
    if not published:
        f.parent.mkdir(exist_ok=True)
        record_json(f, info)
    if read(f) != info:
        raise ValueError("Archive mismatch")
    print(part, counts, digest(f), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "val", "draw"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
