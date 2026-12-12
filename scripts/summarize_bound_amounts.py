"""Check fixed correspondences and paired gather interventions on the E0 archive."""

import argparse
from pathlib import Path

import numpy as np
from audit_seam_reach import ARCHIVE, PILOT
from bind_gather_amounts import MODES
from predict_stitch_program import digest, read, record_json
from summarize_visual_archive import rows
from summarize_visual_mates import interval, write

FIXED = ("gather", "called", "eligible", "matched", "before", "complete")
COUNTS = FIXED + (
    "close",
    "error_micro",
    "changed",
    "t2",
    "strict",
    "directed",
    "exact_directed",
    "over",
    "fixed",
    "harmed",
    "gather_over",
    "gather_fixed",
    "gather_harmed",
    "solver_failed",
)
PAIRS = [
    (a, b)
    for b in ("image", "self", "geometry_shared")
    for a in MODES
    if a != b
    and (
        b == "image"
        or (a != "image" and b == "self")
        or (b == "geometry_shared" and a == "program_shared")
    )
]


def check(r, ref, base, top):
    if any(r[k] != ref[k] for k in FIXED) or any(r[k] < 0 for k in COUNTS):
        raise ValueError("Different denominator")
    if (r["matched"], r["before"], r["complete"]) != tuple(
        int(base[k]) for k in ("matched", "over", "complete")
    ):
        raise ValueError("Changed reference")
    if not (
        r["close"] <= r["eligible"] <= min(r["called"], r["gather"])
        and r["changed"] <= r["called"]
        and 0 <= r["motion_um"] <= 10000
    ):
        raise ValueError("Invalid factors or displacement")
    if r["solver_failed"] or r["t2"] not in (0, 1):
        raise ValueError("Inspect failure before aggregating")
    if (
        r["strict"] != r["complete"] * r["t2"]
        or r["directed"] != r["complete"] * int(not r["over"])
        or r["directed"] > int(base["ceiling"])
        or r["exact_directed"] != r["directed"] * int(top["same_exact"])
    ):
        raise ValueError("Invalid design verdict")
    if r["over"] != r["before"] - r["fixed"] + r["harmed"] or any(
        r["gather_" + k] > r[k] for k in ("fixed", "harmed", "over")
    ):
        raise ValueError("Bad violation accounting")

    def before(x):
        return x["gather_over"] + x["gather_fixed"] - x["gather_harmed"]

    if not 0 <= before(r) == before(ref) <= r["gather"]:
        raise ValueError("Changed original gathers")


def collect(scores, plans, pilot, replay):
    meta = read(scores / "protocol.json")
    cfg = read(plans / "protocol.json")
    if (
        meta["source"] != ARCHIVE
        or meta["predictions"] != digest(plans / "protocol.json")
        or cfg["pilot"] != pilot
        or cfg["plans"] != digest(plans / "plans.json")
    ):
        raise ValueError("Wrong plans")
    ids = list(PILOT if pilot else range(1, 454))
    calls = rows(scores / "cases.csv")
    if [(int(r["rank"]), r["method"]) for r in calls] != [
        (i, m) for i in ids for m in MODES
    ]:
        raise ValueError("Missing or duplicate design")
    tab = {
        (int(r["rank"]), r["method"]): {k: int(r[k]) for k in (*COUNTS, "motion_um")}
        for r in calls
    }
    base, top = [
        rows(Path("reports") / f"generated_{k}_453.csv") for k in ("reach", "novelty")
    ]
    if replay:
        compare = {
            int(r["rank"]): r
            for r in rows(replay / "counts.csv")
            if r["method"] == "visual_program"
        }
        if (
            sorted(compare) != list(range(1, 454))
            or read(replay / "protocol.json")["solver"] != meta["solver"]
        ):
            raise ValueError("Incomplete replay")
    for r in calls:
        i, m = int(r["rank"]), r["method"]
        a = tab[i, m]
        if r["status"] != base[i - 1]["status"] or (
            r["status"] != "ok" and any(a.values())
        ):
            raise ValueError("Changed status")
        check(a, tab[i, "image"], base[i - 1], top[i - 1])
        if m == "image" and replay:
            if any(
                a[k] != int(compare[i][k])
                for k in (
                    "t2",
                    "strict",
                    "directed",
                    "exact_directed",
                    "over",
                    "fixed",
                    "harmed",
                    "complete",
                    "matched",
                    "solver_failed",
                )
            ):
                raise ValueError("Disagrees with full visual replay")
            if (
                r["status"] == "ok"
                and read(scores / f"trace_{i:03d}.json")["image"]["bad"]
                != read(replay / f"trace_{i:03d}.json")["results"]["visual_program"][
                    "failed_indices"
                ]
            ):
                raise ValueError("Different failed seams")
    return tab, ids


def summarize(scores, plans, out, pilot, replay):
    tab, ids = collect(scores, plans, pilot, replay)
    eligible = [i for i in ids if tab[i, "image"]["eligible"]]
    totals = []
    for m in MODES:
        group = [tab[i, m] for i in ids]
        totals.append(
            dict(
                method=m,
                n=len(ids),
                eligible_n=len(eligible),
                **{k: sum(r[k] for r in group) for k in COUNTS},
                max_um=max(r["motion_um"] for r in group),
            )
        )
    contrasts = []
    for ranks, keys in [
        (eligible, ("close",)),
        (ids, ("over", "gather_over", "fixed", "harmed", "t2", "strict", "directed")),
    ]:
        if not ranks:
            continue
        cols = [(a, b, k) for a, b in PAIRS for k in keys]
        delta = np.array(
            [
                [
                    (tab[i, a][k] - tab[i, b][k])
                    / (tab[i, a]["eligible"] if k == "close" else 1)
                    for a, b, k in cols
                ]
                for i in ranks
            ]
        )
        for (a, b, k), d, (mean, lo, hi) in zip(
            cols, delta.T, interval(delta), strict=True
        ):
            contrasts.append(
                {
                    "method": a,
                    "baseline": b,
                    "metric": k,
                    "n": len(ranks),
                    "positive": int((d > 0).sum()),
                    "negative": int((d < 0).sum()),
                    "delta_ppm": mean,
                    "lo_ppm": lo,
                    "hi_ppm": hi,
                }
            )
    out.mkdir(parents=True, exist_ok=False)
    write(out / "summary.csv", totals)
    write(out / "contrasts.csv", contrasts)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "scores": digest(scores / "cases.csv"),
            "replay": digest(replay / "counts.csv") if replay else None,
            "draws": 10000,
            "seed": 1212,
        },
    )
    print(
        len(tab), "rows", len(eligible), "eligible designs", len(contrasts), "contrasts"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("scores", "plans", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--pilot", action="store_true")
    summarize(**vars(parser.parse_args()))
