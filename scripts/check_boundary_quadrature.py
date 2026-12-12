"""Check the fixed 24-node Bézier lengths with an independent adaptive speed integral."""

import argparse
import math
from pathlib import Path

import numpy as np
from audit_boundary_lengths import METHODS, archive_data, errors, failed
from predict_stitch_program import digest, read, record_json
from scipy.integrate import quad
from solve_boundary_guard import STAGES
from summarize_visual_mates import write


def integral(edge):
    if edge.kind in ("line", "arc"):
        return edge.length()
    p = np.asarray(edge.pts, float)
    d = (len(p) - 1) * np.diff(p, axis=0)
    if len(d) == 2:
        (u, v), (x, y) = d
        ax, ay = 0.0, 0.0
        bx, by = x - u, y - v
    elif len(d) == 3:
        (u, v), (x, y), (a, b) = d
        ax, ay = a - 2 * x + u, b - 2 * y + v
        bx, by = 2 * (x - u), 2 * (y - v)
    else:
        raise ValueError("Unexpected curve")

    def speed(t):
        return math.hypot((ax * t + bx) * t + u, (ay * t + by) * t + v)

    points = []
    for coefs in ((ax, bx, u), (ay, by, v)):
        for z in np.roots(coefs):
            if abs(z.imag) < 1e-10 and 0 < z.real < 1:
                points.append(float(z.real))
    value, bound = quad(
        speed,
        0.0,
        1.0,
        epsabs=1e-9,
        epsrel=1e-11,
        points=sorted(set(points)),
        limit=150,
    )
    if not math.isfinite(value) or bound > 1e-6:
        raise ArithmeticError("Unresolved integral")
    return float(value)


def compare(p, truth, stored):
    keys = {tuple(k) for op in truth for k in op[1:3]}
    vals = {k: integral(p.edge(k)) for k in keys}
    adaptive = errors(vals, truth)
    before = failed(stored["analytic"])
    after = failed(adaptive)
    changed = [abs(a - b) for a, b in zip(stored["analytic"], adaptive, strict=True)]
    row = {
        "matched": len(truth),
        "previous": len(before),
        "over": len(after),
        "fixed": len(before - after),
        "harmed": len(after - before),
        "above_10": sum(x > 0.01 for x in changed),
        "max_nm": round(1e6 * max(changed, default=0)),
    }
    for k in STAGES[1:]:
        row[k] = len(failed(stored[k]) - after)
    return row


def run(pred, rules, base, archive, draw, solutions, grade, boundary, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    marker = boundary / "all/done.json"
    seal = read(marker)
    meta = read(boundary / "protocol.json")
    if (
        seal["source"] != digest(boundary / "protocol.json")
        or meta["source"] != digest(grade / "all/done.json")
        or meta["code"] != digest(Path(__file__).with_name("audit_boundary_lengths.py"))
    ):
        raise ValueError("Wrong baseline")
    load = archive_data(pred, rules, base, archive, draw, solutions, grade)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {"source": digest(marker), "code": digest(Path(__file__))},
    )
    stamp = digest(out / "protocol.json")
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        if digest(boundary / name) != seal["files"][name]:
            raise ValueError("Unverified case")
        path = out / name
        if not path.exists():
            _, truth, arms = load(i)
            stored = read(boundary / name)
            values = {
                m: compare(p, truth, stored["errors"][m])
                for m, (p, _, _) in arms.items()
            }
            for m, v in values.items():
                v["lost"] = int(stored["verified"][m] and v["over"] > 0)
            record_json(path, {"rank": i, "source": stamp, "stats": values})
        item = read(path)
        if item["source"] != stamp or item["rank"] != i:
            raise ValueError("Bad score")
        rows.append(item["stats"])
        if i % 100 == 0:
            print(i, flush=True)
    result = []
    for m in METHODS:
        group = [r[m] for r in rows if r]
        total = {
            key: (max if key == "max_nm" else sum)(v[key] for v in group)
            for key in group[0]
        }
        result.append(dict(method=m, n=len(rows), valid=len(group), **total))
    write(out / ("pilot.csv" if first else "all.csv"), result)
    print("complete", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "pred",
        "rules",
        "base",
        "archive",
        "draw",
        "solutions",
        "grade",
        "boundary",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
