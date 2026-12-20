"""Audit the factorial outline comparison and the initial correspondence transfer."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from draw_assignment_prior import ARMS, LEVELS, PLAN
from grade_assignment_prior import DRAW, GRADE, VERIFY, checked, digest, inputs, private
from grade_joint_commands import interval
from grade_typed_links import SUPPORT

FIELDS = (
    "valid",
    "complete",
    "full_rule",
    "feasible",
    "cut_fail",
    "matched",
    "correct",
    "over",
    "iou_ppm",
    "f1_ppm",
    "mean_um",
    "peak_um",
)
BINARY = FIELDS[:5]
CONTRASTS = {
    "adaptive_free": (1, -1, 0, 0),
    "combined_role": (0, 0, 1, -1),
    "combined_adaptive": (-1, 0, 1, 0),
    "interaction": (-1, 1, 1, -1),
}
ORDER = ("adaptive", "free", "combined", "role")


def statistics(rows):
    counts = []
    effects = []
    for subset, n in SUPPORT.items():
        g = [r for r in rows if subset == "all" or r[subset]]
        if len(g) != n:
            raise ValueError("Denominator")
        for arm in ARMS:
            vals = {}
            for k in LEVELS:
                data = [r["results"][r["runs"][arm]]["scores"][k] for r in g]
                a = np.array([[v[m] for m in FIELDS] for v in data], dtype=np.int64)
                if any(
                    not 0
                    <= v["feasible"]
                    <= v["full_rule"]
                    <= v["complete"]
                    <= v["valid"]
                    <= 1
                    for v in data
                ):
                    raise ValueError("Nesting")
                vals[k] = a
                counts.append(
                    {
                        "subset": subset,
                        "n": n,
                        "plan": arm,
                        "decoder": k,
                        **dict(zip(FIELDS, a.sum(0).tolist(), strict=True)),
                        "max_um": int(a[:, -1].max()),
                        "above10": int((a[:, -1] > 10000).sum()),
                    }
                )
            if arm != "base":
                continue
            for name, terms in CONTRASTS.items():
                x = sum(s * vals[k] for s, k in zip(terms, ORDER, strict=True))
                groups, (lo, hi) = interval(x, [r["group"] for r in g])
                for j, m in enumerate(FIELDS):
                    factor = 1 if m in BINARY else 100
                    effects.append(
                        {
                            "subset": subset,
                            "n": n,
                            "groups": groups,
                            "contrast": name,
                            "metric": m,
                            "up": int((x[:, j] > 0).sum()),
                            "down": int((x[:, j] < 0).sum()),
                            "net": int(x[:, j].sum()),
                            "delta": round(float(x[:, j].mean() * 100 / factor), 6),
                            "lo": round(float(lo[j] / factor), 6),
                            "hi": round(float(hi[j] / factor), 6),
                        }
                    )
    (shared,) = [r["shared"] for r in rows if r["shared"]]
    return {
        "assignprior_counts.csv": counts,
        "assignprior_effects.csv": effects,
        "assignprior_trace.csv": [{"decoder": k, **v} for k, v in shared.items()],
    }


def advance(rows):
    a = {r["decoder"]: r for r in rows if r["subset"] == "all" and r["plan"] == "base"}
    u, v = a["combined"], a["role"]
    return (
        u["complete"] > v["complete"]
        and u["feasible"] >= v["feasible"]
        and u["cut_fail"] <= v["cut_fail"] + 5
        and all(u[k] - v[k] >= -2000 * v["n"] for k in ("iou_ppm", "f1_ppm"))
    )


def load_rows(root):
    private(root)
    folder = root / "assignment_grade"
    m, idx = inputs(folder, "all", "grade_assignment_prior")
    if m["sources"] != [DRAW, GRADE[2], VERIFY] or m["plan"] != digest(PLAN):
        raise ValueError("Sources")
    return [checked(folder, idx, i) for i in range(1, 501)]


def save(root, data, published):
    for name, records in data.items():
        path = root / name
        if not path.is_file() and not published:
            with path.open("xb") as f:
                f.write(render(records))
        if (
            path.read_bytes() != render(records)
            or published
            and (Path("reports") / name).read_bytes() != render(records)
        ):
            raise ValueError("Table drift")
        print(name, digest(path))


def run(root, published):
    rows = load_rows(root)
    out = statistics(rows)
    save(root / "assignment_grade/all", out, published)
    print("Advance", advance(out["assignprior_counts.csv"]))
    print(digest(root / "assignment_grade/all/done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
