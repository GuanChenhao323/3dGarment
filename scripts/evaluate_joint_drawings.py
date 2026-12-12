"""End-to-end replay of conditional boundary selection against fixed-mask reranking."""

import argparse
import json
from pathlib import Path

import numpy as np
from couple_image_drawings import ARMS, inputs
from coupled_drawing import basis, design
from generate_coupled_panels import generate, programs
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import rematch
from score_coupled_images import cohort, measure
from score_incidence_rules import evaluate
from summarize_coupled_images import check, merge
from summarize_visual_archive import rows
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

KEYS = ["valid", "no_match", "t2", "complete", "directed", "stable_cut", "post_complete", "post_directed", "matched", "fixed", "harmed", "over", "t1_fail", "iou_ppm", "f1_ppm", "cd_um"]
EFFECTS = ["t2", "complete", "directed", "stable_cut", "post_complete", "iou_ppm", "f1_ppm"]


def pack(ends, shape):
    by = {r["method"]: r for r in shape if r["mode"] == "coupled"}
    result = {}
    for r in ends:
        row = r.copy()
        check(row)
        merge(row, by[r["method"]])
        result[r["method"]] = {k: row[k] for k in KEYS}
    if set(result) != set(ARMS):
        raise ValueError("Method missing")
    return result


def compute(i, raw, prop, inventory, ref):
    if raw["rank"] != i or prop["rank"] != i or raw["status"] != prop["status"]:
        raise ValueError("Changed order")
    if raw["status"] != "ok":
        return {
            "outcome": raw["status"],
            "scores": {m: dict.fromkeys(KEYS, 0) for m in ARMS},
        }
    table, vocab, distance = inventory
    g = raw["geometry"]
    data = basis(g, table, vocab, distance[i - 1])
    prepared = design(g, data)
    plans = programs(g, prop)
    variants = {}
    for m in ARMS:
        try:
            variants[m] = generate(g, data, prepared, plans[m])
        except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as e:
            variants[m] = {"error": str(e)}
    panels = {"rank": i, "variants": variants}
    # Freeze all proposals before any reference is read by the evaluator.
    original, raw_trace = evaluate(i, raw, prop, ref)
    base = json.loads(compact({"rows": original, "trace": raw_trace}))
    ends, trace = measure(i, raw, prop, panels, base, ref)
    result = {"rows": ends, "trace": trace}
    shape, matching = rematch(i, raw, base, panels, result, ref)
    return {
        "outcome": "evaluated",
        "scores": pack(ends, shape),
        "base": base,
        "panels": panels,
        "solved": result,
        "shape": shape,
        "rematched": matching,
    }


def summarize(table):
    totals = []
    contrasts = []
    for subset in ("total", "seen", "unseen"):
        group = [
            x
            for x in table
            if subset == "total" or x["unseen"] == int(subset == "unseen")
        ]
        if not group:
            continue
        n = len(group)
        for arm in ("rerank", "conditional"):
            for m in ARMS:
                items = [r[arm][m] for r in group]
                row = {"support": subset, "arm": arm, "method": m, "n": n}
                for k in KEYS:
                    count = sum(x[k] for x in items)
                    if k.endswith("_ppm"):
                        count = round(count / n)
                    if k == "cd_um":
                        count = round(count / row["valid"]) if row["valid"] else ""
                    row[k] = count
                totals.append(row)
        for m in ARMS:
            for ctrl, prior in [("rerank", m)] + (
                [("conditional", "equal"), ("conditional", "visual_geometry")]
                if m == "visual_program"
                else []
            ):
                d = np.array(
                    [
                        [
                            (r["conditional"][m][k] - r[ctrl][prior][k])
                            / (1e6 if k.endswith("_ppm") else 1)
                            for k in EFFECTS
                        ]
                        for r in group
                    ]
                )
                for k, col, (mu, lo, hi) in zip(EFFECTS, d.T, interval(d), strict=True):
                    contrasts.append(
                        {
                            "support": subset,
                            "method": m,
                            "control": ctrl,
                            "baseline": prior,
                            "metric": k,
                            "n": n,
                            "higher": int((col > 0).sum()),
                            "lower": int((col < 0).sum()),
                            "tied": int((col == 0).sum()),
                            "ppm": mu,
                            "lo_ppm": lo,
                            "hi_ppm": hi,
                        }
                    )
    return totals, contrasts


def run(paired, refs, features, fit, old, new, out, pilot):
    inv = inputs(paired, features, fit, new / "graphs", new / "draw", new / "rules")
    cfg = read(old / "score/protocol.json")
    shape_cfg = read(old / "shape/protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or shape_cfg["score"] != digest(old / "score/protocol.json")
        or shape_cfg["code"]
        != digest(Path(__file__).with_name("rematch_coupled_images.py"))
        or cfg["code"] != digest(Path(__file__).with_name("score_coupled_images.py"))
        or read(old / "structure/protocol.json")["rows"]
        != digest(old / "structure/rows.csv")
        or read(new / "graphs/protocol.json")["original"]
        != read(old / "graphs/protocol.json")["original"]
        or read(new / "graphs/protocol.json")["branch"] != "conditional"
    ):
        raise ValueError("Changed comparison")
    group = [r for r in rows(old / "structure/rows.csv") if r["method"] == "joint"]
    cases = cohort(paired, refs)
    sources = []
    for root in (old, new):
        raw = root / "draw/predictions.json"
        prop = root / "rules/rules.json"
        if (
            read(root / "draw/protocol.json")["predictions"] != digest(raw)
            or read(root / "rules/protocol.json")["rules"] != digest(prop)
            or read(root / "rules/protocol.json")["drawing"]
            != digest(root / "draw/protocol.json")
        ):
            raise ValueError("Unverified draft")
        sources.append((read(raw), read(prop)))
    (a, b), (x, y) = sources
    if any(len(z) != 500 for z in (a, b, x, y, group, cases)):
        raise ValueError("Wrong size")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "old": digest(old / "shape/protocol.json"),
            "inputs": [digest(d / "rules/protocol.json") for d in (old, new)],
            "ref": digest(refs),
            "sources": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "score_incidence_rules",
                    "couple_image_drawings",
                    "generate_coupled_panels",
                    "coupled_drawing",
                    "score_coupled_images",
                    "rematch_coupled_images",
                    "solve_local_seam_graph",
                )
            },
        },
    )
    ids = range(1, 9) if pilot else range(1, 501)
    result = []
    for i in ids:
        name = f"case_{i:03d}.json"
        target = out / name
        old_score = old / "score" / name
        old_shape = old / "shape" / name
        hashes = [digest(old_score), digest(old_shape)]
        if not target.exists():
            s = read(old_score)
            r = read(old_shape)
            if (
                r["hashes"][-1] != hashes[0]
                or int(group[i - 1]["rank"]) != i
                or any(u["rank"] != i for u in s["rows"] + r["rows"])
            ):
                raise ValueError("Changed reference case")
            prev = pack(s["rows"], r["rows"])
            if a[i - 1] == x[i - 1] and b[i - 1] == y[i - 1]:
                audit = {"outcome": "shared", "scores": prev}
            else:
                audit = compute(i, x[i - 1], y[i - 1], inv, cases[i - 1])
            record_json(
                target,
                json.loads(
                    compact(
                        {
                            "hashes": hashes,
                            "rank": i,
                            "unseen": int(group[i - 1]["unseen"]),
                            "rerank": prev,
                            "conditional": audit.pop("scores"),
                            "audit": audit,
                        }
                    )
                ),
            )
        saved = read(target)
        if saved["hashes"] != hashes or saved["rank"] != i:
            raise ValueError("Wrong checkpoint")
        saved["status"] = saved.pop("audit")["outcome"]
        result.append(saved)
        if i % 20 == 0:
            print(i, flush=True)
    totals, effects = summarize(result)
    folder = out / ("pilot" if pilot else "full")
    folder.mkdir(exist_ok=False)
    write(folder / "summary.csv", totals)
    write(folder / "contrasts.csv", effects)
    print("complete", len(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "features", "fit", "old", "new", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
