"""Relate per-image count errors to the training exposure of each count pair."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from anonymous_pattern import CLOSE, END, NEXT, OPEN, plan
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from seam_fragments import signature
from train_typed_links import ARMS

SPEC = Path("docs/count-balance-exposure.md")
FIT = "76884a2817988273c2d7bfe5bdf6642b89ef2fe50ca8bff3e00f75fb6e2af698"
LABELS = ("missing", "up", "down")


def exposure(pairs):
    freq = Counter(pairs)
    normal = sum(np.sqrt(k) for k in freq.values()) / len(pairs)
    return {k: "up" if 1 / np.sqrt(n) > normal else "down" for k, n in freq.items()}


def census(path, stats):
    with np.load(path, allow_pickle=False) as z:
        tokens = z["steps"][:, 0]
        cut = z["offsets"]
    if (
        cut[0]
        or len(cut) != 10001
        or cut[-1] != len(tokens)
        or not np.all(tokens[cut[1:] - 1] == END)
    ):
        raise ValueError("Different cohort")
    p = np.add.reduceat(tokens == NEXT, cut[:-1]) + 1
    s = np.add.reduceat((tokens >= OPEN) & (tokens < CLOSE), cut[:-1])
    if not np.array_equal(s, np.add.reduceat(tokens >= CLOSE, cut[:-1])):
        raise ValueError("Unmatched end")
    stamp = np.stack((p, s, s * 2), axis=1).astype("<i8")
    pairs = list(zip(p.tolist(), s.tolist(), strict=True))
    if (
        hashlib.sha256(stamp.tobytes()).hexdigest() != stats["histogram"]
        or len(set(pairs)) != stats["cells"]
    ):
        raise ValueError("Training inventory changed")
    return exposure(pairs)


def audit(choices, stats, target, lookup):
    z = {k: stats[k] for k in ("valid", "both", "incidence", "oriented", "full")}
    counts = dict.fromkeys(("p_under", "p_over", "s_under", "s_over", *LABELS), 0)
    if "actions" not in choices:
        if stats["valid"]:
            raise ValueError("No prediction")
    else:
        panels, stitches, _ = plan(choices["actions"])
        p, s = len(panels), len(stitches)
        if not stats["valid"] or (
            stats["panels"],
            stats["stitches"],
            stats["both"],
        ) != (int(p == target[0]), int(s == target[1]), int((p, s) == target)):
            raise ValueError("Inconsistent scores")
        counts[lookup.get((p, s), "missing")] = 1
        counts.update(
            p_under=int(p < target[0]),
            p_over=int(p > target[0]),
            s_under=int(s < target[1]),
            s_over=int(s > target[1]),
        )
    return {**z, **counts}


def tables(rows, first):
    scores = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Changed cohort")
        for label in LABELS:
            subset = [r for r in g if r["label"] == label]
            if not subset:
                continue
            for k in ARMS:
                a = [r["scores"][k] for r in subset]
                b = [r["scores"]["base_" + k] for r in subset]
                changes = {}
                for f in a[0]:
                    delta = [x[f] - y[f] for x, y in zip(a, b, strict=True)]
                    changes[f + "_gain"] = delta.count(1)
                    changes[f + "_loss"] = delta.count(-1)
                for arm, group in ((k, a), ("base_" + k, b)):
                    scores.append(
                        dict(
                            support=tag,
                            label=label,
                            method=arm,
                            n=len(group),
                            **{f: sum(x[f] for x in group) for f in group[0]},
                            **(changes if arm == k else dict.fromkeys(changes, 0)),
                        )
                    )
    return {"countfreq_scores.csv": scores}


def run(data, root, paired, refs, first, published):
    private(root)
    names = {
        "count_balance_draw": "plan_count_balance",
        "count_balance_grade": "grade_count_balance",
    }
    src = {k: inputs(root / k, "all", v) for k, v in names.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    m = src["count_balance_grade"][0]
    fit = root / "count_balance_fit/all/done.json"
    token_file = data / "shapes.npz"
    if not (
        digest(fit) == FIT == src["count_balance_draw"][0]["fit"]
        and digest(token_file) == read(data / "protocol.json")["files"]["shapes.npz"]
        and m["inputs"]["count_balance_draw"] == hashes["count_balance_draw"]
        and m["paired"] == digest(paired / "paired.json")
        and m["refs"] == digest(refs)
    ):
        raise ValueError("Changed source")
    lookup = census(token_file, read(fit)["counts"])
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *names.values(),
                "anonymous_pattern",
                "score_coupled_images",
                "marginal_draw",
            )
        ),
        "plan": digest(SPEC),
        "inputs": hashes,
        "fit": FIT,
        "tokens": digest(token_file),
        "paired": m["paired"],
        "refs": m["refs"],
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        ids = {k: f[name] for k, (_, f) in src.items()}
        d, v = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if v["input"]["count_balance_draw"] != ids["count_balance_draw"]:
            raise ValueError("Changed plan")
        obj = json.loads(truth[i - 1]["geometry_text"])
        target = len(obj["panels"]), len(obj["stitches"])
        scores = {
            k: audit(d["plans"][k], s, target, lookup) for k, s in v["scores"].items()
        }
        rows.append(
            {
                "rank": i,
                "input": ids,
                "scores": scores,
                "unseen": v["unseen"],
                "novel": v["novel"],
                "label": lookup.get(target, "missing"),
            }
        )
    out = root / "count_exposure"
    data = tables(rows, first)
    if not published:
        seal(out, stamp, rows, first, data)
    part = "first" if first else "all"
    m, files = inputs(out, part, Path(__file__).stem)
    if stamp != m or any(
        checked(out, files, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different evaluation")
    for k, t in data.items():
        path = out / part / k
        if (
            path.read_bytes() != render(t)
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
