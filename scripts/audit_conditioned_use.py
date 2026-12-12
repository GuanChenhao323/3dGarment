"""Reuse the earlier named-panel decoder to isolate the effect of changing rules alone."""

import argparse
from pathlib import Path

import numpy as np
from audit_program_use import FIELDS, compare
from predict_stitch_program import digest, read, record_json
from summarize_visual_archive import rows
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import expand

BASE = "equal"
TREAT = "visual_program"
ARM_METRICS = ("t2", "strict", "directed", "stable_cut", "iou_ppm", "f1_ppm")


def load_study(root):
    draw, rule, old, score, shape, layout = [
        read(root / k / "protocol.json")
        for k in ("draw", "rules", "old", "score", "shape", "structure")
    ]
    if (
        draw["pilot"]
        or old["pilot"]
        or draw["method"] != "joint"
        or draw["predictions"] != digest(root / "draw/predictions.json")
        or rule["rules"] != digest(root / "rules/rules.json")
        or rule["drawing"] != digest(root / "draw/protocol.json")
        or old["rules"] != digest(root / "rules/protocol.json")
        or score["old"] != digest(root / "old/scores.csv")
        or score["baseline"] != digest(root / "old/protocol.json")
        or shape["score"] != digest(root / "score/protocol.json")
        or shape["draw"] != digest(root / "draw/protocol.json")
        or layout["rows"] != digest(root / "structure/rows.csv")
        or draw["graphs"] != layout["plans"]
        or any(digest(Path(k)) != v for k, v in old["scripts"].items())
    ):
        raise ValueError("Changed named study")
    rosters = [r for r in rows(root / "structure/rows.csv") if r["method"] == "joint"]
    sources = list(
        zip(
            read(root / "draw/predictions.json"),
            read(root / "rules/rules.json"),
            rosters,
            strict=True,
        )
    )
    if len(sources) != 500 or sum(int(r["unseen"]) for r in rosters) != 111:
        raise ValueError("Support")
    return sources


def inspect(root, i, drawing, rules, layout):
    name = f"case_{i:03d}.json"
    src = read(root / "old" / name)
    post = read(root / "shape" / name)
    if (
        post["hashes"] != [digest(root / d / name) for d in ("old", "panels", "score")]
        or not drawing["rank"] == rules["rank"] == int(layout["rank"]) == i
        or any(r["rank"] != i for r in src["rows"] + post["rows"])
    ):
        raise ValueError("Invalid checkpoint")
    outcomes = {v["method"]: v for v in src["rows"]}
    for v in post["rows"]:
        if v["mode"] != "independent":
            continue
        item = outcomes[v["method"]]
        if int(item["status"] in ("ok", "no_match")) != v["valid"]:
            raise ValueError("Changed outcome")
        item.update({k: v[k] for k in ("valid", "stable_cut", "iou_ppm", "f1_ppm")})
    ops = (
        expand(drawing["geometry"], rules[TREAT]) if drawing["status"] == "ok" else None
    )
    trace = src["trace"]
    b, a = outcomes[BASE], outcomes[TREAT]
    result = compare(ops, trace.get("oracle", []), b, a, trace)
    if (
        result["comparable"]
        and result["fixed_vs_equal"] - result["harmed_vs_equal"]
        != b["over"] - a["over"]
    ):
        raise ValueError("Residual count")
    return {
        "rank": i,
        "unseen": int(layout["unseen"]),
        "source": digest(root / "shape" / name),
        **merge_outcomes(result, outcomes),
    }


def merge_outcomes(result, outcomes):
    return {
        **result,
        "scores": {
            m: {k: outcomes[m].get(k, 0) for k in ARM_METRICS} for m in (BASE, TREAT)
        },
    }


def run(root, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    sources = load_study(root)
    data = [
        inspect(root, i, *x) for i, x in enumerate(sources[:8] if first else sources, 1)
    ]
    totals = []
    contrasts = []
    for s in ("total", "seen", "unseen"):
        sub = [r for r in data if s == "total" or r["unseen"] == int(s == "unseen")]
        if not sub:
            continue
        n = len(sub)
        totals.append(
            {"support": s, "n": n, **{k: sum(x[k] for x in sub) for k in FIELDS}}
        )
        a, b = (
            np.array([[r["scores"][m][k] for k in ARM_METRICS] for r in sub])
            for m in (TREAT, BASE)
        )
        units = np.array([1e6 if k.endswith("_ppm") else 1 for k in ARM_METRICS])
        delta = a - b
        for k, c, d, v, (mean, lo, hi) in zip(
            ARM_METRICS, a.T, b.T, delta.T, interval(delta / units), strict=True
        ):
            metric = np.mean if k.endswith("_ppm") else np.sum
            contrasts.append(
                {
                    "support": s,
                    "n": n,
                    "metric": k,
                    "program": round(metric(c)),
                    "equal": round(metric(d)),
                    "higher": int((v > 0).sum()),
                    "lower": int((v < 0).sum()),
                    "tied": int((v == 0).sum()),
                    "diff_ppm": mean,
                    "lo_ppm": lo,
                    "hi_ppm": hi,
                }
            )
    out.mkdir(parents=True, exist_ok=False)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "first": first,
            "helpers": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in ("audit_program_use", "summarize_visual_mates")
            },
            "sources": {
                k: digest(root / k / "protocol.json")
                for k in ("shape", "structure", "rules")
            },
        },
    )
    record_json(out / "details.json", data)
    write(out / "summary.csv", totals)
    write(out / "paired.csv", contrasts)
    print("complete", len(data), len(totals), len(contrasts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
