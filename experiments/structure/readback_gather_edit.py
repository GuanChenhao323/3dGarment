"""Read back donor and receiver lengths. The measured material target is post hoc."""

import argparse
from pathlib import Path

import numpy as np

from experiments.structure import bounded_gather_direction as exp


def upper(chord, length, limit):
    """Convex norm over the relaxed diamond of relative endpoint motions."""
    axes = np.vstack([np.eye(2), -np.eye(2)])
    return float(
        length
        * (
            np.linalg.norm(chord + 2 * limit * axes, axis=1).max()
            / np.linalg.norm(chord)
            - 1
        )
    )


def sample(row, entry):
    p = exp.model.cross.restore_pair(entry, "a")[1]
    codes = entry["rules"]["a"].copy()
    obj = entry["drawing"]["geometry"]
    ops = exp.expand(obj, codes)
    j, y, value = exp.request(ops, lambda k: p.edge(k).length())
    op = ops[j]
    if (j, y, value, op[3]) != (
        row["index"],
        row["receiver"],
        row["after"],
        row["before"],
    ) or value <= op[3]:
        raise ValueError("Request changed")
    codes[j] = [*codes[j][:2], value]
    commands = exp.expand(obj, codes)
    xkey, ykey = map(tuple, op[1:3])
    edge = p.edge(xkey)
    x = edge.length()
    cap = (
        0.0
        if exp.turn.anchored(edge)
        else upper(edge.pts[-1] - edge.pts[0], x, exp.turn.LIMIT)
    )
    if exp.measure(p, p, ops, ykey)["pass"] != row["initial"]:
        raise ValueError("Eligibility drift")
    shifts = {}
    for arm, r in row["results"].items():
        if not r["pass"]:
            continue
        q = exp.turn.transform(p, r["steps"][-1]["motion"])
        stats = exp.measure(p, q, commands, ykey)
        if any(r[k] != v for k, v in stats.items()):
            raise ValueError("Edit readback mismatch")
        dx = q.edge(xkey).length() - x
        dy = q.edge(ykey).length() - y
        if dx > cap + 1e-4:
            raise ValueError("Endpoint envelope exceeded")
        shifts[arm] = (dx, dy)
    return row["initial"], cap, shifts


def summary(rows):
    for group in ("active", "clean"):
        subset = [(cap, s) for init, cap, s in rows if group == "active" or init]
        print(
            group,
            len(subset),
            "below_22",
            sum(c < 22 - 1e-4 for c, _ in subset),
            "max_cap",
            max(c for c, _ in subset),
            flush=True,
        )
        for arm in exp.ARMS:
            dx, dy = np.array([s[arm] for _, s in subset if arm in s]).T
            print(
                arm,
                len(dx),
                "donor_mm_min_mean_max",
                dx.min(),
                dx.mean(),
                dx.max(),
                "receiver_mm_min_mean_max",
                dy.min(),
                dy.mean(),
                dy.max(),
                "donor_within_3_of_start",
                int((abs(dx) <= 3).sum()),
                "donor_within_3_of_25",
                int((abs(dx - 25) <= 3).sum()),
                flush=True,
            )


def run(root, receipt):
    exp.store.old.private(root)
    folder = root / exp.STUDY
    files = exp.store.old.bind(folder, receipt)
    key = exp.prior.STUDY
    parent = exp.store.old.bind(root / key, exp.ARCHIVES[key])
    if exp.read(folder / "protocol.json")["code"] != exp.digest(Path(exp.__file__)):
        raise ValueError("Code drift")
    rows = []
    for i in range(1, 501):
        r = exp.store.old.checked(folder, files, i)
        if r["input"][key] != parent[f"case_{i:03d}.json"]:
            raise ValueError("Parent changed")
        if r["reason"] == "active":
            original = exp.store.old.checked(root / key, parent, i)
            rows.append(sample(r, original["entries"]["a"]))
        if i == 8:
            print("pilot", i, len(rows), flush=True)
    summary(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("receipt")
    run(**vars(p.parse_args()))
