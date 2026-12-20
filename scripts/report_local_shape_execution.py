"""Verify matched execution controls and summarize changes over the original 500 designs."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from execute_local_shape_prior import ALL, ARTIFACTS, BLIND, GRADE, PLAN, SEED
from grade_joint_commands import interval
from grade_typed_links import SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest
from report_free_panel_roles import FIELDS
from trace_command_transfer import LABELS

PAIRS = (
    ("role_original", "free_original"),
    ("role_original", "role_mode"),
    ("role_original", "role_equal"),
    ("role_original", "role_raw"),
    ("role_mode", "free_mode"),
    ("role_equal", "free_equal"),
    ("role_declared", "free_declared"),
)
MEASURES = (
    "complete",
    "full_rule",
    "self_pass",
    "verified",
    "joint",
    "t2",
    "t1_fail",
    "post_complete",
    "over",
    "fixed",
    "harmed",
    "iou_ppm",
    "f1_ppm",
)
STAGES = (
    "valid",
    "complete",
    "full_rule",
    "self_pass",
    "directed",
    "cut_directed",
    "stable_cut",
    "t2",
)


def side(z, joint):
    stage = next(
        (
            q
            for q in STAGES
            if not z[q] and (joint or q not in ("full_rule", "self_pass"))
        ),
        "pass",
    )
    if (stage == "pass") != bool(z["joint" if joint else "verified"]):
        raise ValueError("Wrong endpoint")
    return stage


def tables(rows):
    totals = []
    effects = []
    stages = []
    for subset, n in SUPPORT.items():
        group = [r for r in rows if subset == "all" or r[subset]]
        if len(group) != n:
            raise ValueError("Denominator")
        data = {}
        for arm in (d + "_" + k for d in ("free", "role") for k in ALL):
            a = np.array(
                [[r["scores"][arm][k] for k in FIELDS] for r in group], dtype=np.int64
            )
            data[arm] = a
            totals.append(
                {
                    "subset": subset,
                    "n": n,
                    "arm": arm,
                    **dict(zip(FIELDS, a.sum(0).tolist(), strict=True)),
                }
            )
        for x, y in PAIRS:
            d = data[x] - data[y]
            ng, (lo, hi) = interval(d, [r["group"] for r in group])
            for k in MEASURES:
                if subset != "all" and k not in (
                    "joint",
                    "verified",
                    "t1_fail",
                    "iou_ppm",
                    "f1_ppm",
                ):
                    continue
                j = FIELDS.index(k)
                col = d[:, j]
                scale = 100 if j >= FIELDS.index("over") else 1
                effects.append(
                    {
                        "subset": subset,
                        "n": n,
                        "groups": ng,
                        "arm": x,
                        "baseline": y,
                        "metric": k,
                        "up": int((col > 0).sum()),
                        "down": int((col < 0).sum()),
                        "net": int(col.sum()),
                        "delta": round(float(100 * col.mean() / scale), 6),
                        "lo": round(float(lo[j] / scale), 6),
                        "hi": round(float(hi[j] / scale), 6),
                    }
                )
                if k in ("joint", "verified"):
                    counts = Counter()
                    for r, value in zip(group, col, strict=True):
                        if not value:
                            continue
                        z = r["scores"][x if value < 0 else y]
                        counts[
                            ("gain_" if value > 0 else "loss_") + side(z, k == "joint")
                        ] += 1
                    stages.append(
                        {
                            "subset": subset,
                            "arm": x,
                            "baseline": y,
                            "metric": k,
                            **{
                                p + "_" + s: counts[p + "_" + s]
                                for p in ("gain", "loss")
                                for s in STAGES
                            },
                        }
                    )
    return {
        "shapeexec_counts.csv": totals,
        "shapeexec_effects.csv": effects,
        "shapeexec_changes.csv": stages,
    }


def run(root, published):
    private(root)
    grade = root / "shape_prior_execution_v2"
    solve = root / "shape_prior_solve_v2"
    script = "execute_local_shape_prior"
    info, idx = inputs(grade, "all", script)
    sources = (
        *BLIND,
        ARTIFACTS[1],
        GRADE,
        (solve.name, script, digest(solve / "all/done.json")),
    )
    if info["input"] != [h for _, _, h in sources] or info["plan"] != digest(PLAN):
        raise ValueError("Different inputs")
    files = []
    for name, module, h in sources:
        if digest(root / name / "all/done.json") != h:
            raise ValueError("Hash mismatch")
        files.append(inputs(root / name, "all", module)[1])
    rows = []
    for i in range(1, 501):
        r = checked(grade, idx, i)
        if r["input"] != [f[f"case_{i:03d}.json"] for f in files]:
            raise ValueError("Broken link")
        old = checked(root / ARTIFACTS[1][0], files[2], i)
        base = checked(root / GRADE[0], files[3], i)
        if any(old[k] != r[k] or base[k] != r[k] for k in LABELS):
            raise ValueError("Population changed")
        if any(r["free"][k] != old["scores"][SEED][k] for k in ALL):
            raise ValueError("Control changed")
        scores = {}
        for d in ("free", "role"):
            raw = r[d]["raw"]
            for k in ALL:
                z = r[d][k]
                if sum(z[m] for m in FIELDS[:4]) != 1 or z["peak_um"] > 10000:
                    raise ValueError("Invalid output")
                if z["valid"] and (
                    z["over"] != raw["over"] - z["fixed"] + z["harmed"]
                    or z["matched"] != raw["matched"]
                ):
                    raise ValueError("Inconsistent seam changes")
                side(z, True)
                side(z, False)
                scores[d + "_" + k] = {m: z[m] for m in FIELDS}
            if (
                raw["complete"] != base["scores"][d]["complete"]
                or r[d]["original"]["full_rule"] != base["scores"][d]["full_rule"]
            ):
                raise ValueError("Changed correspondence")
        rows.append({"scores": scores, **{k: r[k] for k in LABELS}})
    print("execution", digest(grade / "all/done.json"))
    out = root / "shape_execution_report/all"
    if not published:
        out.mkdir(parents=True, exist_ok=True)
    for name, table in tables(rows).items():
        data = render(table)
        f = out / name
        if not published and not f.exists():
            with f.open("xb") as stream:
                stream.write(data)
        if (
            f.read_bytes() != data
            or published
            and (Path("reports") / name).read_bytes() != data
        ):
            raise ValueError("Table drift")
        print(name, digest(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
