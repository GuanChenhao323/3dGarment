"""Hold generated coordinates and the independent reference mapping fixed."""

import argparse
from pathlib import Path

import numpy as np
from grade_bundle_neighbors import CONTROL
from predict_program_boxes import (
    ARMS,
    PILOT,
    checked,
    digest,
    expand,
    inputs,
    private,
    seal,
    signature,
)
from report_assignment_prior import save
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import reference
from trace_command_transfer import SOURCES

PRED = "4775c97232589657835817aa5a69e414f561ba42d2302cc8ac94243263204556"
FILES = {
    "program_boxes": "predict_program_boxes",
    "draw": "draw_conditional_links",
    "neutral_grade": "grade_neutral_joint",
    SOURCES[3][0]: SOURCES[3][1],
}
PLAN = Path("docs/program-boxes.md")


def evaluate(b, d, n, f, ref):
    obj = d["drawings"][d["owners"]["joint"]]["free"]["drawing"]["geometry"]
    trace = n["proof"]["initial"]["correspondence"]
    truth = expected(*reference(ref))
    results = {}
    if bool(f["unseen"]) != ("unseen" in n["tags"]):
        raise ValueError("Different split")
    for arm in ARMS:
        rules = b["rules"][arm]
        ops = expand(obj, rules)
        r = score(truth, obj["stitches"], ops, trace)
        z = r["all"]
        if (
            z["match"] != n["scores"]["raw"]["matched"]
            or z["complete"] != n["scores"]["raw"]["complete"]
        ):
            raise ValueError("Reference mapping")
        results[arm] = {
            "changed": int(rules != b["rules"]["typed"]),
            "matched": z["match"],
            "complete": z["complete"],
            "kind": z["kind"],
            "side": z["side"],
            "hit": z["three"],
            "direction": z["full_side"],
            "program": z["full_rule"],
            "gather": r["gather"]["three"],
            "ease": r["ease"]["three"],
            "nonmodal": r["other_gather"]["three"],
        }
    return {
        "scores": results,
        "unseen": f["unseen"],
        "novel": f["novel"],
        "group": n["exact"],
        "support": b["support"],
        "winners": len(b["chosen"].get("whole", [])),
        "disagree": int(b["rules"]["whole"] != b["rules"]["separate"]),
    }


def tables(rows):
    counts = []
    effects = []
    for level, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        g = [r for r in rows if level == "all" or r[level]]
        if len(g) != n:
            raise ValueError("Missing design")
        _, ix = np.unique([r["group"] for r in g], return_inverse=True)
        size = np.bincount(ix)
        if level == "all" and len(size) != 325:
            raise ValueError("Strata")
        boot = np.random.default_rng(1212).integers(len(size), size=(10000, len(size)))
        den = size[boot].sum(1)
        for a in ARMS:
            z = [r["scores"][a] for r in g]
            header = {"subset": level, "arm": a, "n": n}
            counts.append(
                {
                    **header,
                    "supported": sum(r["support"] > 0 for r in g),
                    "single_train": sum(r["support"] == 1 for r in g),
                    "multi_win": sum(r["winners"] > 1 for r in g),
                    "disagree": sum(r["disagree"] for r in g),
                    **{k: sum(x[k] for x in z) for k in z[0]},
                }
            )
            if a == "whole":
                continue
            for k in ("program", "direction", "hit"):
                delta = np.asarray(
                    [r["scores"]["whole"][k] - r["scores"][a][k] for r in g]
                )
                total = np.bincount(ix, weights=delta)
                low, high = np.percentile(total[boot].sum(1) / den, [2.5, 97.5])
                effects.append(
                    {
                        **header,
                        "metric": k,
                        "better": int((delta > 0).sum()),
                        "worse": int((delta < 0).sum()),
                        "delta": int(delta.sum()),
                        "mean_ppm": round(1e6 * delta.mean()),
                        "lo_ppm": round(1e6 * low),
                        "hi_ppm": round(1e6 * high),
                    }
                )
    lookup = {(r["subset"], r["arm"]): r["program"] for r in counts}
    if (
        lookup["all", "typed"] != 94
        or lookup["all", "mode"] != 89
        or counts[0]["complete"] != 181
    ):
        raise ValueError("Controls")
    print(
        "Advance",
        all(
            lookup["all", "whole"] >= lookup["all", a] + 3 for a in ARMS if a != "whole"
        )
        and lookup["unseen", "whole"] >= lookup["unseen", "typed"] - 1,
    )
    return {"boxprog_counts.csv": counts, "boxprog_effects.csv": effects}


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    neutral = src["neutral_grade"][0]
    m = src["program_boxes"][0]
    if not (
        h["program_boxes"] == PRED
        and h["neutral_grade"] == CONTROL
        and h[SOURCES[3][0]] == SOURCES[3][2]
        and neutral["paired"] == digest(paired / "paired.json")
        and neutral["refs"] == digest(refs)
        and m["plan"] == digest(PLAN)
        and m["sources"]["draw"] == h["draw"]
    ):
        raise ValueError("Source")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(PLAN),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "grade_bundle_neighbors",
                    "score_rule_recovery",
                    "score_coupled_images",
                    "score_stitch_program",
                    "report_assignment_prior",
                    "trace_command_transfer",
                )
            ),
        },
    }
    out = root / "program_boxes_grade"
    if not published:
        truth = cohort(paired, refs)
        rows = []
        for i in PILOT if first else range(1, 501):
            sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
            b, d, n, f = [checked(root / k, t, i) for k, (_, t) in src.items()]
            if not b["input"]["draw"] == sig["draw"] == n["input"]["draw"]:
                raise ValueError("Input")
            rows.append({"rank": i, "input": sig, **evaluate(b, d, n, f, truth[i - 1])})
        seal(out, stamp, rows, first)
    part = "first" if first else "all"
    print(digest(out / part / "done.json"))
    if first:
        return
    old, idx = inputs(out, part, Path(__file__).stem)
    if old != stamp:
        raise ValueError("Different protocol")
    rows = [checked(out, idx, i) for i in range(1, 501)]
    save(out / "all", tables(rows), published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("first", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
