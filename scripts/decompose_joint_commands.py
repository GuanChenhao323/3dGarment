"""Post hoc paired decomposition of the frozen combined command contrast."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_joint_commands import ALL, TESTS, difference, interval
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature

GRADED = "42192d8da77c69f1e4158e74a2ac6f5fdb0e484b1b95bec8a2d3fe52132ab7bc"
FIELDS = ("donor", "full", "exact_full")
STEPS = {
    "training": (0, 1),
    "reader": (1, 2),
    "commit": (2, 3),
    "sum_vs_control": (0, 2),
    "joint_vs_control": (0, 3),
}


def path(run, k):
    v = [
        run["marginal_base"]["mode_" + k],
        run["typed_base"]["mode_" + k],
        run["typed_base"][k],
        run["typed_joint"][k],
    ]
    if v[-1] - v[0] != difference(run, TESTS["combined"], k) or v[-1] - v[
        2
    ] != difference(run, TESTS["commit"], k):
        raise ValueError("Wrong endpoints")
    return v


def tables(rows, first):
    if first:
        return {}
    changes = []
    totals = []
    for sub, n in SUPPORT.items():
        group = [r for r in rows if sub == "all" or r[sub]]
        if len(group) != n:
            raise ValueError("Wrong population")
        labels = [r["group"] for r in group]
        for k in FIELDS:
            x = np.array([[r["path"][s][k] for s in ALL] for r in group], int)
            for s, a in zip(ALL, x.sum(0), strict=True):
                totals.append(
                    {
                        "subset": sub,
                        "n": n,
                        "seed": s,
                        "metric": k,
                        "control": int(a[0]),
                        "typed_mode": int(a[1]),
                        "typed_sum": int(a[2]),
                        "typed_joint": int(a[3]),
                    }
                )
            diff = np.stack(
                [x[:, :, b] - x[:, :, a] for a, b in STEPS.values()], axis=2
            )
            if not np.array_equal(diff[:, :, :3].sum(2), diff[:, :, -1]):
                raise ValueError("Non-additive path")
            mean = diff.mean(1)
            ng, (lo, hi) = interval(mean, labels)
            for j, step in enumerate(STEPS):
                d = diff[:, :, j]
                changes.append(
                    {
                        "subset": sub,
                        "n": n,
                        "groups": ng,
                        "metric": k,
                        "step": step,
                        "gains": int((d > 0).sum()),
                        "losses": int((d < 0).sum()),
                        "gain_designs": int((mean[:, j] > 0).sum()),
                        "loss_designs": int((mean[:, j] < 0).sum()),
                        "mean_net": round(float(mean[:, j].sum()), 5),
                        "pp": round(float(100 * mean[:, j].mean()), 5),
                        "lo": round(float(lo[j]), 5),
                        "hi": round(float(hi[j]), 5),
                    }
                )
    return {"jointpath_steps.csv": changes, "jointpath_totals.csv": totals}


def run(root, first, published):
    private(root)
    src = root / "command_verdicts"
    out = root / "command_path"
    _, idx = inputs(src, "all", "grade_joint_commands")
    if digest(src / "all/done.json") != GRADED:
        raise ValueError("Changed grades")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "grade_joint_commands",
                "marginal_draw",
                "repeat_typed_grade",
                "grade_typed_links",
            )
        ),
        "grades": GRADED,
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        record = checked(src, idx, i)
        rows.append(
            {
                "rank": i,
                "input": idx[f"case_{i:03d}.json"],
                **{k: record[k] for k in ("group", "unseen", "novel")},
                "path": {
                    s: {k: path(record["runs"][s], k) for k in FIELDS} for s in ALL
                },
            }
        )
    part = "first" if first else "all"
    t = tables(rows, first)
    if not published:
        seal(out, stamp, rows, first, t)
    info, files = inputs(out, part, Path(__file__).stem)
    if info != stamp:
        raise ValueError("Changed protocol")
    for r in rows:
        if checked(out, files, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed case")
    for name, data in t.items():
        f = out / part / name
        if (
            render(data) != f.read_bytes()
            or published
            and render(data) != (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Table drift")
        print(name, digest(f))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
