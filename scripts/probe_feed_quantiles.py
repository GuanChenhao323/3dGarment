"""Test whether one shared quantile covers a garment. This proxy keeps donor lengths fixed."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from score_live_address import cohorts
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from train_signed_feed import HIGH, LOW, K

from sewable.gen.stitch_program import compact

LEVELS = (0.5, 0.3, 0.7, 0.1, 0.9)
MODES = ("image", "shuffled", "mixture")


def plans(laws, rules, free, mode, rank):
    rng = np.random.default_rng(1212 + rank)
    values = {}
    cost = np.zeros(len(LEVELS))
    for i, r in enumerate(rules):
        if not r:
            continue
        j = r[1]
        p = np.exp(laws["mixture" if mode == "mixture" else "image"][i][j])
        if p.shape != (K,) or not np.isfinite(p).all() or abs(p.sum() - 1) > 1e-8:
            raise ValueError("Invalid distribution")
        ids = np.searchsorted(p.cumsum(), LEVELS)
        if mode == "shuffled":
            rng.shuffle(ids[1:])
        inverse = 1 - LOW - ids * (HIGH - LOW) / (K - 1)
        if mode != "mixture" and abs(inverse[0] - 1 / r[2]) > 1e-8:
            raise ValueError("Median changed")
        values[i] = inverse
        a, b = free[i][j], free[i][1 - j]
        cost += abs(a * inverse - b)
    return values, int(cost.argmin())


def probe(p, d, g, b, v, err):
    block = d["paths"]["plain"]
    m = block["owners"]["separate"]
    entry = block["entries"][m]
    valid = g["scores"]["plain"]["separate"]["valid"]
    if not valid:
        if entry["rules"] or p["probabilities"]:
            raise ValueError("Invalid prediction")
        return {}
    free = v["drafts"]["free"]["before"]
    rules = entry["rules"]
    proposals = {k: plans(p["probabilities"], rules, free, k, p["rank"]) for k in MODES}
    # Only the following evaluation reads grade traces or reference addresses.
    proof = b["proof"]["late"] if m == "prior" else g["proof"]["plain"][m]
    ops = {pair(*op[1:3]): op for op in proof["initial"]["ops"]}
    geo = entry["drawing"]["geometry"]
    q = restore(parse_output(compact(geo), "geometry")[0], **entry["solution"]["step"])
    fail = {k: np.zeros(len(LEVELS), dtype=int) for k in MODES}
    upper = {k: 0 for k in MODES}
    eligible = 0
    other = 0
    for s in err["links"]:
        i = s["stitch"]
        stitch = geo["stitches"][i]
        op = ops[pair(*stitch[:2])]
        r = rules[i]
        good = op[0] == "gather" and r and tuple(stitch[r[1]]) == tuple(op[1])
        if not good:
            other += int(s["reason"] != "ok")
            continue
        eligible += 1
        donor = q.edge(tuple(op[1])).length()
        for k, (values, _) in proposals.items():
            bad = donor * abs(values[i] - 1 / op[3]) > 3
            fail[k] += bad
            upper[k] += int(bad.all())
        if (residual(q, op) > 3) != (s["reason"] != "ok"):
            raise ValueError("Wrong original address")
    return {
        k: {
            "eligible": eligible,
            "other": other,
            "bad": v.tolist(),
            "lower": upper[k],
            "pick": proposals[k][1],
        }
        for k, v in fail.items()
    }


def report(rows, first):
    table = []
    for tag, g in [("pilot", rows)] if first else cohorts(rows):
        for label, grp in [("all", g), ("complete", [r for r in g if r["complete"]])]:
            for k in MODES:
                seq = [
                    r["tests"][k]
                    for r in grp
                    if r["tests"] and r["tests"][k]["eligible"]
                ]
                if not seq:
                    continue
                stats = {}
                for name, fn in [
                    ("median", lambda x: x["bad"][0]),
                    ("geometry", lambda x: x["bad"][x["pick"]]),
                    ("best", lambda x: min(x["bad"])),
                    ("independent", lambda x: x["lower"]),
                ]:
                    stats[name + "_over"] = sum(fn(x) for x in seq)
                    stats[name + "_pass"] = sum(
                        fn(x) == 0 and x["other"] == 0 for x in seq
                    )
                table.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "subset": label,
                        "method": k,
                        "designs": len(seq),
                        "eligible": sum(x["eligible"] for x in seq),
                        "role_clean": sum(x["other"] == 0 for x in seq),
                        "changed_index": sum(x["pick"] != 0 for x in seq),
                        **stats,
                    }
                )
    return {"probe.csv": table}


def run(pred, draw, grade, base, vec, errors, out, first):
    roots = (pred, draw, grade, base, vec, errors)
    names = (
        "probe_feed_images",
        "draw_signed_feed",
        "grade_signed_feed",
        "grade_panel_vectors",
        "draw_panel_vectors",
        "attribute_program_errors",
    )
    meta, h = zip(
        *(inputs(p, "all", m) for p, m in zip(roots, names, strict=True)), strict=True
    )
    if not out.resolve().is_relative_to(Path.home().resolve()) or meta[0][
        "draw"
    ] != digest(draw / "all/done.json"):
        raise ValueError("Wrong archives")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *names,
                    "train_signed_feed",
                    "score_live_address",
                    "free_boundary_lengths",
                    "compare_visible_repairs",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                )
            ),
            "inputs": [digest(p / "all/done.json") for p in roots],
            "levels": list(LEVELS),
            "seed": 1212,
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        p, d, g, b, v, e = [
            checked(root, ff, i) for root, ff in zip(roots, h, strict=True)
        ]
        hashes = [ff[name] for ff in h]
        if (
            p["input"] != hashes[1]
            or e["input"][1:4] != [hashes[1], hashes[3], hashes[2]]
            or d["base"] != hashes[4]
            or b["input"] != hashes[4]
        ):
            raise ValueError("Unpaired studies")
        tests = probe(p, d, g, b, v, e)
        row = {
            "rank": i,
            "input": hashes,
            "source": stamp,
            "tests": tests,
            **{k: e[k] for k in ("complete", "unseen", "novel", "population")},
        }
        record_json(out / name, row)
        rows.append(row)
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "draw", "grade", "base", "vec", "errors", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
