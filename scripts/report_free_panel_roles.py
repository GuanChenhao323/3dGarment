"""Reconcile sealed Free solves and independent grades, then report paired changes."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from execute_free_panel_roles import CHECK, PLAN, POLICIES, PRED, SLOTS
from grade_joint_commands import ALL, interval
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature
from trace_command_transfer import LABELS, SOURCES

ARMS = ("raw", "equal", "mode", "original", *POLICIES)
FIELDS = (
    "generation_rejected",
    "relation_rejected",
    "solver_failed",
    "valid",
    "complete",
    "matched",
    "full_rule",
    "self_pass",
    "directed",
    "cut_directed",
    "stable_cut",
    "t2",
    "strict",
    "verified",
    "joint",
    "t1_fail",
    "post_complete",
    "lost",
    "reassigned",
    "over",
    "fixed",
    "harmed",
    "iou_ppm",
    "f1_ppm",
    "peak_um",
)
COMPARE = ("shape", "edge", "shift", "original", "mode", "equal")
METRICS = (
    "self_pass",
    "directed",
    "verified",
    "joint",
    "t1_fail",
    "t2",
    "post_complete",
    "over",
    "fixed",
    "harmed",
    "iou_ppm",
    "f1_ppm",
)


def summaries(
    rows, first, arms=ARMS, target="panel", compare=COMPARE, prefix="roleexec"
):
    if first:
        return {}
    totals = []
    effects = []
    stages = []
    for sub, n in SUPPORT.items():
        group = [r for r in rows if sub == "all" or r[sub]]
        if len(group) != n:
            raise ValueError("Population")
        x = np.array(
            [
                [[[r["scores"][s][k][m] for m in FIELDS] for k in arms] for s in ALL]
                for r in group
            ]
        )
        for j, k in enumerate(arms):
            for h, s in enumerate(ALL):
                totals.append(
                    {
                        "subset": sub,
                        "n": n,
                        "seed": s,
                        "arm": k,
                        **dict(zip(FIELDS, x[:, h, j].sum(0).tolist(), strict=True)),
                    }
                )
        for m in compare:
            d = x[:, :, arms.index(target)] - x[:, :, arms.index(m)]
            y = d.mean(1)
            ng, (l, u) = interval(y, [v["group"] for v in group])
            if sub == "all":
                for metric in ("full_rule", *METRICS):
                    j = FIELDS.index(metric)
                    scale = 100 if j >= FIELDS.index("over") else 1
                    effects.append(
                        {
                            "baseline": m,
                            "metric": metric,
                            "n": n,
                            "groups": ng,
                            "positive": int((d[:, :, j] > 0).sum()),
                            "negative": int((d[:, :, j] < 0).sum()),
                            "higher_images": int((y[:, j] > 0).sum()),
                            "lower_images": int((y[:, j] < 0).sum()),
                            "net": int(d[:, :, j].sum()),
                            "delta": round(float(100 * y[:, j].mean() / scale), 6),
                            "lo": round(float(l[j] / scale), 6),
                            "hi": round(float(u[j] / scale), 6),
                        }
                    )
            for k in ("full_rule", "verified", "joint"):
                j = FIELDS.index(k)
                a = d[:, :, j]
                changes = Counter()
                for i, r in enumerate(group):
                    for t, s in enumerate(ALL):
                        if a[i, t]:
                            lose = r["scores"][s][m if a[i, t] > 0 else target]
                            stage = next(
                                (
                                    q
                                    for q in (
                                        "valid",
                                        "complete",
                                        "full_rule",
                                        "self_pass",
                                        "directed",
                                        "cut_directed",
                                        "stable_cut",
                                        "t2",
                                    )
                                    if not lose[q]
                                    and (
                                        k == "joint"
                                        or q not in ("full_rule", "self_pass")
                                        or k == "full_rule"
                                    )
                                ),
                                "other",
                            )
                            changes[
                                ("gain" if a[i, t] > 0 else "loss") + "_" + stage
                            ] += 1
                stages.append(
                    {
                        "subset": sub,
                        "baseline": m,
                        "metric": k,
                        "gain": int((a > 0).sum()),
                        "loss": int((a < 0).sum()),
                        **{
                            p + "_" + f: changes[p + "_" + f]
                            for p in ("gain", "loss")
                            for f in (
                                "valid",
                                "complete",
                                "full_rule",
                                "self_pass",
                                "directed",
                                "cut_directed",
                                "stable_cut",
                                "t2",
                                "other",
                            )
                        },
                    }
                )
    return {
        f"{prefix}_counts.csv": totals,
        f"{prefix}_effects.csv": effects,
        f"{prefix}_changes.csv": stages,
    }


def validate(d, p, g, c, sol, grade):
    scores = {}
    combined = d["entries"] + sol["fresh"]
    for s in ALL:
        cases = grade["runs"][s]
        u = p["runs"][s]
        for m in ("raw", "equal", "mode", "original"):
            if cases[m] != g["scores"][s][m]:
                raise ValueError("Changed control")
        for slot, k in SLOTS.items():
            entry = combined[sol["runs"][s][slot]]
            z = cases[k]
            if entry["draft"] != u or entry["rules"] != p["results"][str(u)].get(
                "commands", {}
            ).get(k, []):
                raise ValueError("Command swap")
            if sum(z[q] for q in FIELDS[:4]) != 1 or z["peak_um"] > 10000:
                raise ValueError("Invalid projection")
            if z["valid"]:
                if (
                    z["full_rule"] != c["scores"][s][k]["mapped_full"]
                    or z["matched"] != cases["raw"]["matched"]
                    or z["over"] != cases["raw"]["over"] - z["fixed"] + z["harmed"]
                ):
                    raise ValueError("Inconsistent counts")
                if (
                    z["verified"] != z["t2"] * z["stable_cut"]
                    or z["joint"] != z["verified"] * z["full_rule"] * z["self_pass"]
                ):
                    raise ValueError("Invalid endpoint")
        scores[s] = {k: {q: cases[k][q] for q in FIELDS} for k in ARMS}
    return scores


def run(root, first, published):
    private(root)
    out = root / "free_panel_report"
    base = (
        SOURCES[2],
        PRED,
        SOURCES[3],
        CHECK,
        *(
            (k, "execute_free_panel_roles", digest(root / k / "all/done.json"))
            for k in ("free_panel_solutions", "free_panel_execution")
        ),
    )
    idx = []
    for k, script, h in base:
        folder = root / k
        meta, files = inputs(folder, "all", script)
        if digest(folder / "all/done.json") != h:
            raise ValueError("Changed source")
        idx.append(files)
    if meta["origins"] != [h for _, _, h in base[:-1]] or meta["slots"] != SLOTS:
        raise ValueError("Changed arm ordering")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "grade_joint_commands",
                "marginal_draw",
                "repeat_typed_grade",
                "grade_typed_links",
                "execute_free_panel_roles",
                "compare_vertex_transfer",
                "draw_port_stream",
                "trace_command_transfer",
            )
        ),
        "sources": [h for _, _, h in base],
        "plan": digest(PLAN),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        keys = [f[f"case_{i:03d}.json"] for f in idx]
        rec = [checked(root / k, f, i) for (k, _, _), f in zip(base, idx, strict=True)]
        last = rec[-1]
        if last["input"] != keys[:-1] or rec[-2]["input"] != keys[:2]:
            raise ValueError("Broken link")
        rows.append(
            {
                "rank": i,
                "input": keys,
                **{k: last[k] for k in LABELS},
                "new": last["new"],
                "scores": validate(*rec),
            }
        )
    print("fresh solves", sum(r["new"] for r in rows))
    part = "first" if first else "all"
    t = summaries(rows, first)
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
