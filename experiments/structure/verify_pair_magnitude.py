"""Check S210 against independent address enumeration and scalar calculations."""

import argparse
import math
from pathlib import Path

import numpy as np
from anonymous_pattern import END, NEXT
from score_stitch_program import reference
from train_stitch_vertex import links

from experiments.structure import pair_magnitude as src

old = src.old


def ports(tokens, obj):
    # Enumerate panel edges in output order independently of action addresses.
    edges = []
    closes = []
    for p in obj["panels"]:
        if len(p["edges"]) != len(p["verts"]):
            raise ValueError("Boundary cardinality")
        offset = len(edges)
        for j in range(len(p["edges"])):
            edges.append((p["name"], j))
            closes.append(offset + (j + 1) % len(p["edges"]))
        edges.append(None)
        closes.append(None)
    if len(tokens) != len(edges) or any(
        (t in (NEXT, END)) != (e is None) for t, e in zip(tokens, edges, strict=True)
    ):
        raise ValueError("Panel boundary mismatch")
    ids, nxt, *_ = links(tokens)
    for (a, b, _), (i, j, _) in zip(obj["stitches"], ids.tolist(), strict=True):
        if (
            (edges[i], edges[j]) != (tuple(a), tuple(b))
            or int(nxt[i]) != closes[i]
            or int(nxt[j]) != closes[j]
        ):
            raise ValueError("Wrong side or endpoint")


def predicted_ratio(code):
    if code == 0:
        return 1.0
    kind, side, value = code
    if kind != "gather" or side not in (0, 1) or value <= 1:
        raise ValueError("Unexpected request")
    return value if side == 0 else 1 / value


def target_ratio(rel, u, v):
    args = rel.args
    donor, receiver = tuple(args["a"]), tuple(args["b"])
    if {donor, receiver} != {u, v}:
        raise ValueError("Wrong target stitch")
    if rel.type in ("seam_equal", "ease"):
        return 1.0
    if rel.type != "gather":
        raise ValueError("Unknown instruction")
    return float(args["r"]) if u == donor else 1.0 / float(args["r"])


def goals(x, y, p, r, m):
    # Ratios denote length(first) / length(second) regardless of donor.
    def nearest(k):
        second = (k * x + y) / (k * k + 1)
        return (k * second, second)

    def at_length(k, n):
        second = n / math.hypot(k, 1)
        return (k * second, second)

    a = nearest(p)
    return {
        "predicted": a,
        "direction": at_length(r, math.hypot(*a)),
        "magnitude": at_length(p, m),
        "both": at_length(r, m),
        "project": nearest(r),
    }


def check(entries, expected):
    values = {k: np.array([v[k] for v in expected]) for k in expected[0]}
    values["global"] = values["direction"] * (
        np.linalg.norm(values["both"]) / np.linalg.norm(values["predicted"])
    )
    if set(values) != set(entries):
        raise ValueError("Missing arm")
    worst = 0.0
    for k, v in values.items():
        actual = np.asarray(entries[entries[k].get("owner", k)]["goal"])
        if v.shape != actual.shape or not np.allclose(v, actual, rtol=2e-6, atol=2e-5):
            raise ValueError(f"Length goal mismatch for {k}")
        worst = max(worst, float(np.max(np.abs(v - actual))))
    return worst


def run(root, paired, refs, archive):
    folder = root / src.STUDY
    tag = old.read(folder / "protocol.json")
    idx = old.bind(folder, archive)
    if (
        tag["refs"] != old.digest(refs)
        or tag["paired"] != old.digest(paired / "paired.json")
        or tag["archives"] != src.ARCHIVES
        or tag["code"] != old.digest(Path(src.__file__))
    ):
        raise ValueError("Changed archive")
    parents = [(root / k, old.bind(root / k, h)) for k, h in src.ARCHIVES.items()]
    cohort = old.cohort(paired, refs)
    worst = 0.0
    matched = seams = checked = 0
    zeros = affected = 0
    for i in range(1, 501):
        row = old.checked(folder, idx, i)
        if row["input"] != [f[f"case_{i:03d}.json"] for _, f in parents]:
            raise ValueError("Wrong sources")
        plan, d, location, sep = [old.checked(p, f, i) for p, f in parents]
        item = d["drawings"][d["owners"]["joint"]]
        obj = item["free"]["drawing"]["geometry"]
        ports(plan["plans"]["joint"]["actions"], obj)
        checked += len(obj["stitches"])
        if row["eligible"] != sep["order"] or bool(row["eligible"]) != bool(
            location["scores"]
        ):
            raise ValueError("Eligibility drift")
        if not row["eligible"]:
            if row["entries"] or any(any(u.values()) for u in row["scores"].values()):
                raise ValueError("Incompatible credit")
            continue
        m = {tuple(a): tuple(b) for a, b in location["addresses"]}
        gt, constraints = reference(cohort[i - 1])
        expected = []
        zero = 0
        for (a, b, _), code, (x, y) in zip(
            obj["stitches"],
            item["entries"]["separate"]["rules"],
            item["free"]["before"],
            strict=True,
        ):
            u, v = m[tuple(a)], m[tuple(b)]
            rel = constraints.seam_relation_for_stitch(u, v)
            r = target_ratio(rel, u, v)
            lengths = (gt.edge(u).length(), gt.edge(v).length())
            if min(lengths) == 0:
                if max(lengths) <= 0 or rel.type != "seam_equal":
                    raise ValueError("Unexpected degenerate reference")
                zero += 1
            target = math.hypot(*lengths)
            expected.append(goals(x, y, predicted_ratio(code), r, target))
        worst = max(worst, check(row["entries"], expected))
        if zero != row["zero_sides"]:
            raise ValueError("Lost a zero-length reference")
        zeros += zero
        affected += int(zero > 0)
        matched += 1
        seams += len(expected)
        if i == 8:
            print("Pilot verified", matched, seams, flush=True)
    if (matched, seams, zeros, affected) != (301, 6452, 5, 3):
        raise ValueError("Changed comparable cohort")
    print(
        "Checked images, generated pairs, compatible images, mapped pairs, scalar lengths, max error in mm",
        500,
        checked,
        matched,
        seams,
        12 * seams,
        worst,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("archive")
    run(**vars(cli.parse_args()))
