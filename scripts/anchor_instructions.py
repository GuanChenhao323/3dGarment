"""Predict a seam instruction from one fixed edge and test two possible partners."""

import argparse
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from boundary_bundles import encode
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_stitch_address_table import config, swap, vote
from grade_edge_budgets import SEAL
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from prepare_anonymous import declaration, measured
from probe_length_swaps import comparison
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

SWAPS = "1ee758b9e20fe6135780a6749089a2d0e364ed87044ae29705469bfec4d9d475"
SPEC = Path("docs/anchor-instructions.md")
METHODS = ("declared", "measured", "equal", "request")
FEATURES = ("image", "mean", "shift")


def decode(values):
    c, v = vote(values)
    return ["ease" if c <= 2 else "gather", (c - 1) % 2, v] if c else 0


def train(objects):
    rows = defaultdict(list)
    n = 0
    for o in objects:
        n += 1
        masks = encode(o)
        for (a, b, _), c, m in zip(
            o["stitches"], o["relations"], measured(o), strict=True
        ):
            for i, (p, j) in enumerate((a, b)):
                rows[compact([p, masks[p,], j])].append(
                    [(swap(k) if i else k, v) for k, v, _ in (declaration(c), m)]
                )
    return (
        {k: [decode(s) for s in zip(*v, strict=True)] for k, v in sorted(rows.items())},
        n,
        sum(map(len, rows.values())),
    )


def meta():
    return {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": signature(
            (
                "boundary_bundles",
                "fit_stitch_address_table",
                "prepare_anonymous",
                "audit_stitch_novelty",
                "probe_length_swaps",
                "grade_edge_budgets",
                "rank_edge_budgets",
                "marginal_draw",
                "summarize_visual_mates",
                "check_plan_evidence",
            )
        ),
        "spec": digest(SPEC),
    }


def objects(paired, size):
    for r in islice(records(paired / "program.train.jsonl"), size):
        if r["split"] != "train":
            raise ValueError("Wrong split")
        yield json.loads(target_of(r))


def fit(root, paired, small):
    private(root)
    out = root / "edge_request_fit"
    out.mkdir(exist_ok=True)
    args = {**meta(), "training": config(paired)}
    record_json(out / "protocol.json", args)
    folder = out / ("first" if small else "all")
    if not small and read(out / "first/done.json")["n"] != 128:
        raise ValueError("Missing pilot")
    folder.mkdir(exist_ok=True)
    size = 128 if small else 10000
    lookup, n, count = train(objects(paired, size))
    if n != size or (not small and count != 603324):
        raise ValueError("Wrong training size")
    record_json(folder / "requests.json", lookup)
    record_json(
        folder / "done.json",
        {
            "n": n,
            "count": count,
            "source": digest(out / "protocol.json"),
            "tables": digest(folder / "requests.json"),
        },
    )
    print(n, count, len(lookup), digest(folder / "done.json"))


def evaluate(base, old, table):
    codes = {}
    lengths = {}
    for p, row in base["budgets"].items():
        for j, v in zip(
            [i for i, t in enumerate(row["mask"]) if t], row["lengths"], strict=True
        ):
            codes[p, j] = table[compact([p, row["mask"], j])]
            lengths[p, j] = v
    results = []
    for trial in old["trials"]:
        a, b = [[tuple(e) for e in join] for join in trial["joins"]]
        for i in (0, 1):
            u, v = a[i], a[1 - i]
            x, y = b[i], b[1 - i]
            out = []
            for j, vals in enumerate(
                zip(lengths[u], lengths[v], lengths[x], lengths[y], strict=True)
            ):
                t = [
                    comparison(*vals, c, d)
                    for c, d in zip(codes[u], codes[x], strict=True)
                ]
                request, equal = trial["scores"][i][j]
                if equal != comparison(*vals, 0, 0):
                    raise ValueError("Different control")
                out.append([*t, equal, request])
            results.append({"directed": trial["unequal"], "scores": out})
    return results


def summarize(rows):
    totals = []
    contrasts = []
    for group, flag, n, m in (
        ("all", None, 413, 6318),
        ("plain", 0, 413, 4612),
        ("directed", 1, 123, 1706),
    ):
        parts = [
            [t["scores"] for t in r["tests"] if flag is None or t["directed"] == flag]
            for r in rows
        ]
        values = np.array([np.mean(x, axis=0) for x in parts if x])
        raw = np.array([z for x in parts for z in x])
        if values.shape != (n, 3, 4) or raw.shape != (m, 3, 4):
            raise ValueError("Changed trials")
        for j, feature in enumerate(FEATURES):
            desc = {"group": group, "feature": feature, "designs": n, "trials": m}
            for k, method in enumerate(METHODS):
                z = raw[:, j, k]
                totals.append(
                    dict(
                        **desc,
                        method=method,
                        win=int((z > 0).sum()),
                        tie=int((z == 0).sum()),
                        loss=int((z < 0).sum()),
                        design_ppm=round(1e6 * float(values[:, j, k].mean())),
                    )
                )
            diffs = values[:, j, :1] - values[:, j, 1:]
            for k, (d, lo, hi) in enumerate(interval(diffs)):
                contrasts.append(
                    dict(
                        **desc,
                        control=METHODS[k + 1],
                        delta_ppm=int(d),
                        lo_ppm=int(lo),
                        hi_ppm=int(hi),
                    )
                )
    return {"edge_request_scores.csv": totals, "edge_request_pairs.csv": contrasts}


def grade(root, paired, first, published):
    private(root)
    fitdir = root / "edge_request_fit"
    folder = fitdir / "all"
    stamp = read(folder / "done.json")
    if not (
        stamp["source"] == digest(fitdir / "protocol.json")
        and stamp["n"] == 10000
        and stamp["tables"] == digest(folder / "requests.json")
        and read(fitdir / "protocol.json") == {**meta(), "training": config(paired)}
    ):
        raise ValueError("Stale predictor")
    table = read(folder / "requests.json")
    p = root / "edge_budget_plans"
    q = root / "swap_length_zero_grade"
    out = root / "edge_request_grade"
    a, af = inputs(p, "all", "rank_edge_budgets")
    b, bf = inputs(q, "all", "probe_length_swaps")
    if not (
        digest(p / "all/done.json") == SEAL
        and b["plans"] == SEAL
        and digest(q / "all/done.json") == SWAPS
        and a["paired"] == digest(paired / "paired.json")
        and a["seam"] == digest(Path("sewable/check/seamline.py"))
    ):
        raise ValueError("Wrong study")
    args = {
        **meta(),
        "plans": SEAL,
        "swaps": SWAPS,
        "fit": digest(folder / "done.json"),
    }
    if published:
        before, idx = inputs(out, "all", Path(__file__).stem)
        if before != args:
            raise ValueError("Stale grades")
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        plan, old = checked(p, af, i), checked(q, bf, i)
        if old["input"][0] != af[name]:
            raise ValueError("Misaligned plans")
        r = {
            "rank": i,
            "input": [af[name], bf[name]],
            "tests": evaluate(plan["candidates"][0], old, table),
        }
        if published and checked(out, idx, i) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed scores")
        rows.append(r)
    t = {} if first else summarize(rows)
    if published:
        for k, v in t.items():
            if (
                not render(v)
                == (Path("reports") / k).read_bytes()
                == (out / "all" / k).read_bytes()
            ):
                raise ValueError("Report mismatch")
        print("Verified anchor instructions and paired design averages")
        return
    seal(out, args, rows, first, t)
    for k in t:
        print(k, digest(out / "all" / k))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    for k in ("pilot", "fit", "first", "all", "published"):
        g.add_argument("--" + k, action="store_true")
    a = p.parse_args()
    if a.pilot or a.fit:
        fit(a.root, a.paired, a.pilot)
    else:
        grade(a.root, a.paired, a.first, a.published)
