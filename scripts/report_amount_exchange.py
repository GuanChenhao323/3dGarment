"""Aggregate amount contrasts and feasibility without transferring raw designs."""

import argparse
from pathlib import Path

import numpy as np
from amount_randomization import randomize
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_live_address import cohorts
from seam_fragments import signature
from summarize_visual_mates import interval

METRICS = (
    "useful",
    "passed",
    "request",
    "error_um",
    "over",
    "verified",
    "failed_variable",
)
POLICIES = ("own", "median", "assisted")


def values(row, key):
    return row["scores"][row["owners"][str(key)]]


def blocks(rows):
    seen = set()
    data = []
    counts = dict.fromkeys(
        (
            "repeated",
            "changing",
            "groups",
            "changing_groups",
            "variable",
            "roles",
            "changing_variable",
            "changing_roles",
            "present",
            "changing_present",
        ),
        0,
    )
    for i, r in enumerate(rows, 1):
        if i in seen:
            continue
        ids = r["peers"]
        if i != min(ids) or ids != sorted(set(ids)) or seen.intersection(ids):
            raise ValueError("Overlapping groups")
        members = [rows[t - 1] for t in ids]
        if any(
            z["peers"] != ids or z["rank"] != j or z["owners"][str(j)] != "own"
            for z, j in zip(members, ids, strict=True)
        ):
            raise ValueError("Invalid donor pool")
        seen.update(ids)
        data.append(
            np.array(
                [[[values(a, j)[k] for k in METRICS] for j in ids] for a in members],
                np.int64,
            )
        )
        if len(ids) == 1:
            continue
        vary = {len({z["owners"][str(j)] for j in ids}) > 1 for z in members}
        if len(vary) != 1:
            raise ValueError("Changed selectable amounts")
        counts["repeated"] += len(ids)
        counts["groups"] += 1
        changed = vary.pop()
        if changed:
            counts["changing"] += len(ids)
            counts["changing_groups"] += 1
        for k in ("variable", "roles", "present"):
            count = sum(
                values(z, "own")[k] if k != "present" else int(z["reference"] > 0)
                for z in members
            )
            counts[k] += count
            counts["changing_" + k] += int(changed) * count
    return data, counts


def compare(rows):
    data, counts = blocks(rows)
    obs, exp, p = randomize(data)
    return [
        {
            "metric": k,
            "n": len(rows),
            "observed": int(z),
            "expected_millionths": round(e * 1e6),
            "p_ppm": round(t * 1e6),
            **counts,
        }
        for k, z, e, t in zip(METRICS, obs, exp, p, strict=True)
    ]


def bounds(rows):
    eligible = [r for r in rows if r["bounds"]]
    if any(
        bool(r["bounds"]) != bool(r["reference"] and values(r, "own")["complete"])
        for r in rows
    ):
        raise ValueError("Missing full layout")
    result = []
    for k in ("all", "variable"):
        radii = [r["bounds"][k] for r in eligible]
        finite = [x for x in radii if x is not None]
        result.append(
            {
                "scope": k,
                "n": len(rows),
                "eligible": len(eligible),
                "feasible": len(finite),
                **{
                    "within_" + str(j): sum(x <= j + 1e-7 for x in finite)
                    for j in (5, 10, 15, 20, 30, 50)
                },
                "median_um": round(1000 * np.median(finite)) if finite else 0,
                "verified_assist": sum(
                    values(r, "assisted")["verified"] for r in eligible
                ),
            }
        )
    return result


def report(rows, first):
    table = []
    pairs = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for m in POLICIES:
            items = [values(r, m) for r in group]
            counts = {k: sum(z[k] for z in items) for k in items[0]}
            counts.update(
                reference=sum(r["reference"] for r in group),
                complete_variable=sum(bool(r["bounds"]) for r in group),
                complete_miss=sum(z["complete"] * z["failed_variable"] for z in items),
                verified_variable=sum(
                    z["verified"]
                    for r, z in zip(group, items, strict=True)
                    if r["reference"]
                ),
                **{
                    k: sum(r["support"][i] for r in group)
                    for i, k in enumerate(
                        ("exact_prior", "local_prior", "global_prior")
                    )
                },
            )
            table.append({"support": tag, "method": m, "n": len(group), **counts})
        if first or tag not in ("total", "other", "unseen"):
            continue
        for ctrl in ("median", "assisted"):
            delta = np.array(
                [
                    [values(r, "own")[k] - values(r, ctrl)[k] for k in METRICS]
                    for r in group
                ]
            )
            for k, col, (avg, lo, hi) in zip(
                METRICS, delta.T, interval(delta), strict=True
            ):
                pairs.append(
                    {
                        "support": tag,
                        "n": len(group),
                        "method": "own",
                        "control": ctrl,
                        "metric": k,
                        "higher": int(sum(col > 0)),
                        "lower": int(sum(col < 0)),
                        "sum": int(col.sum()),
                        "mean_millionths": int(avg),
                        "lo_millionths": int(lo),
                        "hi_millionths": int(hi),
                    }
                )
    return {
        "amounts.csv": table,
        "radii.csv": bounds(rows),
        **({} if first else {"pairs.csv": pairs, "exchange.csv": compare(rows)}),
    }


def run(grade, out, first):
    name = "grade_amount_exchange"
    meta, files = inputs(grade, "all", name)
    _, pilot = inputs(grade, "first", name)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(pilot) != 8
        or any(files[k] != h for k, h in pilot.items())
    ):
        raise ValueError("Changed pilot")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta["helpers"],
                **signature(
                    (
                        name,
                        "amount_randomization",
                        "score_live_address",
                        "summarize_visual_mates",
                    )
                ),
            },
            "grade": digest(grade / "all/done.json"),
        },
    )
    rows = [checked(grade, files, i) for i in range(1, 9 if first else 501)]
    finish(out, "first" if first else "all", {}, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("grade", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
