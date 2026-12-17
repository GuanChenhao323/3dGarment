"""Evaluate initialization variability without counting images more than once."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import METRICS, SUPPORT, evaluate
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from repeat_typed_fit import ARMS, SEED, SEEDS
from score_coupled_images import cohort
from seam_fragments import signature
from summarize_visual_mates import interval

PRIOR = "b9ad262a525e4c7aa420049f604aad67231bc8c04f0f0f6bcea44e4c13cc1156"
ALL = tuple(map(str, (SEED, *SEEDS)))
PAIRED = ("both", "incidence", "oriented", "exact")
CONTROLS = ("shuffled", "marginal")


def transitions(typed, other):
    if typed["incidence"] == other["incidence"]:
        return None
    direction, loser = ("gain", other) if typed["incidence"] else ("loss", typed)
    if not loser["valid"]:
        kind = "invalid"
    elif not loser["panels"]:
        kind = "panels"
    elif not loser["stitches"]:
        kind = "stitches"
    else:
        kind = "partners"
    return direction + "_" + kind


def means(rows, control):
    delta = np.array(
        [
            [
                [
                    r["runs"][s]["scores"]["typed"][k]
                    - r["runs"][s]["scores"][control][k]
                    for k in PAIRED
                ]
                for s in ALL
            ]
            for r in rows
        ]
    )
    return delta.mean(axis=1)


def summarize(rows):
    scores = []
    pairs = []
    averages = []
    decisions = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Support drift")
        if not g:
            continue
        for seed in ALL:
            runs = [r["runs"][seed] for r in g]
            for m in ARMS:
                info = {"support": tag, "seed": int(seed), "method": m, "n": len(g)}
                scores.append(
                    {
                        **info,
                        **{k: sum(v["scores"][m][k] for v in runs) for k in METRICS},
                        **{
                            f"{r}_{k}": sum(v["rules"][m][r][k] for v in runs)
                            for r in ("operations", "mode")
                            for k in (
                                "match",
                                "three",
                                "full_rule",
                                "unique_designs",
                                "unique_seams",
                            )
                        },
                    }
                )
            for control in CONTROLS:
                a = [v["scores"]["typed"] for v in runs]
                b = [v["scores"][control] for v in runs]
                changes = [transitions(x, y) for x, y in zip(a, b, strict=True)]
                detail = {
                    d + "_" + k: changes.count(d + "_" + k)
                    for d in ("gain", "loss")
                    for k in ("invalid", "panels", "stitches", "partners")
                }
                for k in PAIRED:
                    z = np.array([x[k] - y[k] for x, y in zip(a, b, strict=True)])
                    pairs.append(
                        {
                            "support": tag,
                            "seed": int(seed),
                            "control": control,
                            "metric": k,
                            "n": len(g),
                            "gain": int(sum(z > 0)),
                            "loss": int(sum(z < 0)),
                            "net": int(z.sum()),
                            **(
                                detail if k == "incidence" else dict.fromkeys(detail, 0)
                            ),
                        }
                    )
        if len(rows) != 500:
            continue
        for control in CONTROLS:
            delta = means(g, control)
            pooled = cluster([r["group"] for r in g], delta)
            for k, (avg, lo, hi), t in zip(
                PAIRED, interval(delta), pooled, strict=True
            ):
                net = [
                    r["net"]
                    for r in pairs
                    if r["support"] == tag
                    and r["control"] == control
                    and r["metric"] == k
                ]
                if (
                    len(net) != len(ALL)
                    or avg != t["delta_ppm"]
                    or avg != round(sum(net) * 1e6 / (len(ALL) * n))
                ):
                    raise ValueError("Wrong seed aggregation")
                averages.append(
                    {
                        "support": tag,
                        "control": control,
                        "metric": k,
                        "n": n,
                        "seeds": len(ALL),
                        "groups": t["groups"],
                        "delta_ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                        "graph_lo": t["lo_ppm"],
                        "graph_hi": t["hi_ppm"],
                    }
                )
                if control == "marginal" and k == "incidence":
                    wins = [
                        r["operations_three"] - r["mode_three"]
                        for r in scores
                        if r["support"] == tag and r["method"] == "typed"
                    ]
                    decisions.append(
                        {
                            "support": tag,
                            "seeds": len(ALL),
                            "all_negative": int(max(net) < 0),
                            "reversed": int(max(net) > 0 and min(net) < 0),
                            "consistent_cost": int(
                                max(net) < 0 and max(hi, t["hi_ppm"]) < 0
                            ),
                            "local_gain_all": int(min(wins) > 0),
                        }
                    )
    result = {"typed_repeat_scores.csv": scores, "typed_repeat_pairs.csv": pairs}
    if averages:
        result.update(
            {
                "typed_repeat_average.csv": averages,
                "typed_repeat_decision.csv": decisions,
            }
        )
    return result


def run(root, paired, refs, first, published):
    private(root)
    p = root / "typed_repeat_draw"
    q = root / "typed_grade"
    m, idx = inputs(p, "all", "repeat_typed_draw")
    b, files = inputs(q, "all", "grade_typed_links")
    if not (
        digest(q / "all/done.json") == PRIOR
        and m["baseline"] == b["draw"]
        and m["fit"] == digest(root / "typed_repeats/all/done.json")
        and m["plan"] == digest(Path("docs/typed-repeat.md"))
        and m["paired"] == digest(paired / "paired.json")
        and b["refs"] == digest(refs)
    ):
        raise ValueError("Changed baseline or references")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **b["helpers"],
            **m["helpers"],
            **signature(("grade_typed_links", "repeat_typed_draw")),
        },
        "predictions": digest(p / "all/done.json"),
        "baseline": PRIOR,
        "plan": m["plan"],
    }
    out = root / "typed_repeat_grade"
    if published:
        meta, saved = inputs(out, "all", Path(__file__).stem)
        if meta != stamp:
            raise ValueError("Stale aggregate")
        for k, t in summarize([checked(out, saved, i) for i in range(1, 501)]).items():
            if (
                render(t) != (out / "all" / k).read_bytes()
                or render(t) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed summary")
        print("Verified initialization check")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        filename = f"case_{i:03d}.json"
        row = checked(p, idx, i)
        base = checked(q, files, i)
        if row["input"] != base["input"][0]:
            raise ValueError("Different image")
        runs = {str(SEED): {k: base[k] for k in ("scores", "rules")}}
        for seed in ALL[1:]:
            r = evaluate(
                {"plans": {"joint": row["joint"], **row["plans"][seed]}},
                base,
                truth[i - 1],
            )
            runs[seed] = {k: r[k] for k in ("scores", "rules")}
        rows.append(
            {
                "rank": i,
                "input": [idx[filename], files[filename]],
                "runs": runs,
                **{k: base[k] for k in ("unseen", "novel", "group")},
            }
        )
    data = summarize(rows)
    seal(out, stamp, rows, first, data)
    print(render(data["typed_repeat_scores.csv"][:9]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
