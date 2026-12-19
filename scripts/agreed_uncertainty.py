"""Check the concentration of local gather effects within designs."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from predict_stitch_program import digest
from shared_targets import scope, strict

GRADE = "58445e9a1f7adaaff69c09152f95f497063065789027e72aea450ade6a360087"


def effects(rows):
    rng = np.random.default_rng(1212)
    w = rng.multinomial(
        len(rows), np.full(len(rows), 1 / len(rows)), size=10000
    ).astype(float)
    output = []
    for group in ("all", "ease", "gather", "nonmodal"):
        values = []
        for row in rows:
            g = [v for v in row["targets"] if scope(v, group)]
            values.append(
                [len(g), *(sum(strict(t[k]) for t in g) for k in ("E", "P", "X"))]
            )
        counts = np.array(values)
        for a, b in (("E", "P"), ("X", "P"), ("X", "E")):
            delta = counts[:, 1 + "EPX".index(a)] - counts[:, 1 + "EPX".index(b)]
            sample = w @ np.column_stack((delta, counts[:, 0])).astype(float)
            if not np.all(sample[:, 1] > 0):
                raise ValueError("Undefined interval")
            lo, hi = np.percentile(100 * sample[:, 0] / sample[:, 1], [2.5, 97.5])
            output.append(
                {
                    "first": a,
                    "second": b,
                    "group": group,
                    "n_designs": len(rows),
                    "with_target": int((counts[:, 0] > 0).sum()),
                    "requests": int(counts[:, 0].sum()),
                    "better": int((delta > 0).sum()),
                    "worse": int((delta < 0).sum()),
                    "net": int(delta.sum()),
                    "max_gain": int(delta.max()),
                    "max_loss": int(-delta.min()),
                    "points": round(100 * float(delta.sum()) / counts[:, 0].sum(), 4),
                    "lower": round(float(lo), 4),
                    "upper": round(float(hi), 4),
                }
            )
    return output


def run(root, published):
    src = root / "grade_agreed_values"
    if digest(src / "all/done.json") != GRADE:
        raise ValueError("Different study")
    _, index = inputs(src, "all", "grade_agreed_values")
    result = effects([checked(src, index, i) for i in range(1, 501)])
    base = root / "agreed_uncertainty/all"
    path = base / "agreed_uncertainty.csv"
    data = render(result)
    if not published and not path.exists():
        base.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            handle.write(data)
    if path.read_bytes() != data or (
        published and data != Path("reports", path.name).read_bytes()
    ):
        raise ValueError("Effects changed")
    print(digest(path))
    print(path.read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
