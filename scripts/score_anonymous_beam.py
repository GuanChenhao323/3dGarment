"""Compare the selected anonymous plan with the coverage of all completed beam entries."""

import argparse
import json
from pathlib import Path

import numpy as np
from anonymous_pattern import END, NEXT, plan
from audit_stitch_novelty import records
from beam_anonymous import BATCH, WIDTH
from predict_stitch_program import digest, read, record_json
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import ARMS
from sewable.gen.train import target_of

OPTIONS = ("greedy", "sum", "mean", "any")
METRICS = ("valid", "panel_count", "stitch_count", "runs", "exact")


def shape(tokens):
    names, pairs, _ = plan(tokens)
    sizes = {}
    start = 0
    for i, t in enumerate(tokens):
        if t in (NEXT, END):
            sizes[names[len(sizes)]] = i - start
            start = i + 1
    return sizes, [(tuple(a), tuple(b), f) for a, b, f in pairs]


def compare_path(pred, target):
    return {
        "valid": 1,
        "panel_count": int(len(pred[0]) == len(target[0])),
        "stitch_count": int(len(pred[1]) == len(target[1])),
        "runs": int(contour_key(*pred, True) == contour_key(*target, True)),
        "exact": int(contour_key(*pred) == contour_key(*target)),
    }


def classify(candidates, target):
    if len(candidates) > WIDTH:
        raise ValueError("Overfull beam")
    scores = [r["logp"] for r in candidates]
    if (
        not np.isfinite(scores).all()
        or scores != sorted(scores, reverse=True)
        or any(v > 0 for v in scores)
    ):
        raise ValueError("Changed ordering")
    if not scores:
        return {m: dict.fromkeys(METRICS, 0) for m in OPTIONS[1:]}
    means = [r["logp"] / len(r["actions"]) for r in candidates]
    results = [compare_path(shape(r["actions"]), target) for r in candidates]
    return {
        "sum": results[0],
        "mean": results[int(np.argmax(means))],
        "any": {k: max(x[k] for x in results) for k in METRICS},
    }


def summarize(data):
    totals = []
    effects = []
    for subset in ("total", "seen", "unseen"):
        g = [
            r
            for r in data
            if subset == "total" or r["unseen"] == int(subset == "unseen")
        ]
        if not g:
            continue
        n = len(g)
        for a in ARMS:
            for m in OPTIONS:
                totals.append(
                    {
                        "support": subset,
                        "arm": a,
                        "selection": m,
                        "n": n,
                        **{k: sum(r[a][m][k] for r in g) for k in METRICS},
                    }
                )
            for m in OPTIONS[1:]:
                d = np.array(
                    [[r[a][m][k] - r[a]["greedy"][k] for k in METRICS] for r in g]
                )
                for key, x, (avg, lo, hi) in zip(
                    METRICS, d.T, interval(d), strict=True
                ):
                    effects.append(
                        {
                            "support": subset,
                            "arm": a,
                            "selection": m,
                            "metric": key,
                            "n": n,
                            "higher": int((x > 0).sum()),
                            "lower": int((x < 0).sum()),
                            "tied": int((x == 0).sum()),
                            "ppm": avg,
                            "lo_ppm": lo,
                            "hi_ppm": hi,
                        }
                    )
    return totals, effects


def run(paired, pred, beam, out, pilot):
    cfg = read(beam / "protocol.json")
    src = read(pred / "protocol.json")
    val = paired / "geometry.val.jsonl"
    train = paired / "geometry.train.jsonl"
    if (
        cfg["code"] != digest(Path(__file__).with_name("beam_anonymous.py"))
        or cfg["prediction"] != digest(pred / "protocol.json")
        or src["pilot"]
        or src["paired"] != digest(paired / "paired.json")
        or read(paired / "paired.json")["val"]["geometry"]["sha256"] != digest(val)
        or read(paired / "paired.json")["train"]["geometry"]["sha256"] != digest(train)
    ):
        raise ValueError("Study mismatch")
    seen = set()
    ids = set()
    for r in records(train):
        if r["split"] != "train" or r["design_id"] in ids:
            raise ValueError("Wrong split")
        ids.add(r["design_id"])
        seen.add(contour_key(*structure(json.loads(target_of(r)))))
    n = 8 if pilot else 500
    cases = list(records(val))
    if (
        len(ids) != 10000
        or len(cases) != 500
        or len({r["design_id"] for r in cases} - ids) != 500
        or any(c["split"] != "val" for c in cases)
    ):
        raise ValueError("Incomplete design split")
    data = []
    hashes = []
    for a in ARMS:
        name = f"{a}/legal/draw.json"
        if digest(pred / name) != src["files"][name]:
            raise ValueError("Changed greedy predictions")
        prior = read(pred / name)
        if len(prior) != 500:
            raise ValueError("Missing baseline")
        for start in range(0, n, BATCH):
            path = beam / a / f"batch_{start+1:03d}.json"
            hashes.append(digest(path))
            block = read(path)
            if block["start"] != start or len(block["paths"]) != min(BATCH, n - start):
                raise ValueError("Unpaired search")
            for j, candidates in enumerate(block["paths"], start):
                target = structure(json.loads(target_of(cases[j])))
                if a == ARMS[0]:
                    data.append(
                        {"rank": j + 1, "unseen": int(contour_key(*target) not in seen)}
                    )
                if prior[j]["rank"] != j + 1:
                    raise ValueError("Wrong order")
                greedy = (
                    compare_path(structure(prior[j]["geometry"]), target)
                    if prior[j]["status"] == "ok"
                    else dict.fromkeys(METRICS, 0)
                )
                data[j][a] = {"greedy": greedy, **classify(candidates, target)}
    if len(data) != n or (not pilot and sum(x["unseen"] for x in data) != 111):
        raise ValueError("Lost design")
    totals, effects = summarize(data)
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(beam / "protocol.json"),
            "batches": hashes,
            "topology": digest(Path(__file__).with_name("stitch_topology.py")),
        },
    )
    record_json(out / "details.json", data)
    write(out / "summary.csv", totals)
    write(out / "contrasts.csv", effects)
    print("complete", n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "pred", "beam", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
