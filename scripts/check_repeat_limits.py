"""Locate radius failures by removing other inequalities with the same geometric domain."""

import argparse
from pathlib import Path

from assignment_ease import compact, expand, minimum_motion, parse_output
from repeat_assignment_grade import (
    DRAW,
    SEEDS,
    checked,
    digest,
    private,
    read,
    save,
    signature,
)

SCORES = "fcaf03a2cf0c2c7f8b2c25c6cd6a626f9439e02d771d398a612723de76dad31a"


def bounds(plan, z):
    d = plan["drawing"]["geometry"]
    p = parse_output(compact(d), "geometry")[0]
    ops = expand(d, plan["rules"]["original"])

    def r(v, k="replay"):
        x, _ = minimum_motion(p, v, k)
        if x is None:
            raise ValueError("No finite solution")
        return x

    a = r(ops)
    b = r(ops, "plain")
    c = r(ops, "reserve")
    stored = z["solutions"]["original"]
    if (
        any(
            abs(stored["radii"][k] - x) > 1e-5
            for k, x in [("plain", b), ("reserve", c)]
        )
        or not a <= b + 1e-5
        or not b <= c + 1e-5
    ):
        raise ValueError("Replay")
    peaks = [r([v]) for v in ops]
    if max(peaks) > a + 1e-5:
        raise ValueError("Nested domain")
    return {
        "hard": a,
        "plain": b,
        "reserve": c,
        "single": max(peaks),
        "blocks": sum(x > 10.00001 for x in peaks),
        "cause": ops[peaks.index(max(peaks))][0],
        "fallback": stored["fallback"]["reserve"],
    }


def run(root, published):
    private(root)
    d = root / "assignment_repeat"
    g = root / "assignment_repeat_grade"
    meta = read(g / "protocol.json")
    if not (
        digest(d / "all.json") == DRAW
        and digest(g / "all.json") == SCORES
        and signature(meta["helpers"]) == meta["helpers"]
    ):
        raise ValueError("Archives")
    a = read(d / "all.json")["files"]
    b = read(g / "all.json")["files"]
    rows = []
    for i in read(d / "protocol.json")["schedule"]:
        s = checked(g, b, i)
        for seed in SEEDS:
            v = s["runs"][seed]
            if not v["initial"]["complete"]:
                continue
            t = checked(d, a, i)["runs"][seed]
            if s["input"] != a[f"case_{i:03d}.json"]:
                raise ValueError("Different prediction")
            rows.append(
                {
                    "fit": seed,
                    "image": i,
                    "program": compact(t),
                    "full": v["initial"]["full_rule"],
                    **bounds(t, v),
                }
            )
    out = []
    for seed in (*SEEDS, "both"):
        for sub in ("complete", "correct"):
            group = [
                r
                for r in rows
                if (seed == "both" or seed == r["fit"])
                and (sub == "complete" or r["full"])
            ]
            values = {
                "fit": seed,
                "subset": sub,
                "cases": len(group),
                "designs": len({r["image"] for r in group}),
                "inputs": len({(r["image"], r["program"]) for r in group}),
                "radius_fallbacks": sum(r["fallback"] == "infeasible" for r in group),
            }
            for k in ("hard", "plain", "reserve", "single"):
                x = [r[k] for r in group]
                values.update(
                    {
                        k + "_min": round(min(x), 6),
                        k + "_max": round(max(x), 6),
                        k + "_over": sum(v > 10.00001 for v in x),
                    }
                )
            values["blocking_seams"] = sum(r["blocks"] for r in group)
            for k in ("seam_equal", "ease", "gather"):
                values["worst_" + k] = sum(
                    r["cause"] == k and r["blocks"] > 0 for r in group
                )
            out.append(values)
    save(root / "assignment_grade/all", {"assignrepeat_limits.csv": out}, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
