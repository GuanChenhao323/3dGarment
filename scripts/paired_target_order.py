"""Reorder only reference panels on sealed paired development outputs."""

import argparse
from dataclasses import replace
from pathlib import Path

import paired_fallback as source
from predict_stitch_program import digest
from seam_fragments import signature

from sewable.eval.sewability import intent_transfer

BASE = "4b9544cf4136e9d2958297bd3c3d76dfb5346a8f6c8a4cff474307167477dac5"
KEYS = ("complete", "t2", "strict")
SPEC = Path("docs/paired-target-order.md")


def evaluate(d, old, truth, arm, text, original):
    item = d["drawings"][arm]
    controls = {k: original[arm + "_" + k] for k in source.ARMS[arm]}
    try:
        p = source.parse_output(text, arm)[0]
    except source.ERRORS as exc:
        if item != {"invalid": str(exc)} or not all(
            v["rejected"] for v in controls.values()
        ):
            raise ValueError("Different invalid input") from exc
        return {arm + "_" + k: {**v, "changed": 0} for k, v in controls.items()}
    target, graph = truth
    other = replace(target, panels=dict(reversed(list(target.panels.items()))))
    g, info = intent_transfer(p, other, graph)
    changed = int(info["per_stitch"] != old["proof"][arm]["initial"])
    matched = {source.pair(*op[1:3]) for op in source.matched_ops(g)}
    keys = {source.pair(s.a, s.b) for s in p.stitches}
    if (
        len(matched) != info["n_gt_match"]
        or info["n_declared"]
        or len(keys) != len(p.stitches)
        or any(v["rejected"] for v in controls.values())
    ):
        raise ValueError("Bad transfer")
    complete = int(0 < len(keys) == len(matched) == len(target.stitches))
    if not changed:
        if any(v["complete"] != complete for v in controls.values()):
            raise ValueError("Changed completeness")
        return {arm + "_" + k: {**v, "changed": 0} for k, v in controls.items()}
    scores = {}
    memo = {}
    for k in controls:
        q = p
        if k != "raw":
            v = item["variants"][k]
            if "owner" in v:
                v = item["variants"][v["owner"]]
            if v["status"] != "ok" or v["vertices"].keys() != p.panels.keys():
                raise ValueError("Invalid projection")
            q = p.copy()
            for name, panel in q.panels.items():
                panel.vertices[:] = v["vertices"][name]
                panel.sync_edges()
        addr = tuple(panel.vertices.tobytes() for panel in q.panels.values())
        if addr not in memo:
            memo[addr] = source.score(q, g, matched, keys)
        a = memo[addr]

        scores[arm + "_" + k] = {
            **a,
            "rejected": 0,
            "complete": complete,
            "strict": complete * a["t2"],
            "changed": 1,
        }
    return scores


def tables(rows):
    scores = []
    paired = []
    for k in sorted(rows[0]["original"]):
        values = [(r["original"][k], r["reverse"][k]) for r in rows]
        for j, order in enumerate(("original", "reverse")):
            stats = {"method": k, "order": order, "n": len(rows)}
            stats.update({f: sum(v[j][f] for v in values) for f in source.FIELDS})
            stats["changed"] = sum(v[j].get("changed", 0) for v in values)
            for f in KEYS:
                d = [v[j][f] - v[0][f] for v in values]
                stats[f + "_gain"] = d.count(1)
                stats[f + "_loss"] = d.count(-1)
            scores.append(stats)
        if k == source.PRED:
            continue
        for f in KEYS:

            def outcome(r, o, f=f, k=k):
                return r[o][source.PRED][f], r[o][k][f]

            before = [outcome(r, "original") for r in rows]
            after = [outcome(r, "reverse") for r in rows]
            d = [a - b for a, b in before]
            e = [a - b for a, b in after]
            paired.append(
                {
                    "control": k,
                    "metric": f,
                    "n": len(rows),
                    "orig_gain": d.count(1),
                    "orig_loss": d.count(-1),
                    "rev_gain": e.count(1),
                    "rev_loss": e.count(-1),
                    "outcome_changes": sum(
                        x != y for x, y in zip(before, after, strict=True)
                    ),
                    "contrast_changes": sum(x != y for x, y in zip(d, e, strict=True)),
                    "net_change": sum(e) - sum(d),
                }
            )
    return {"paired_order_scores.csv": scores, "paired_order_differences.csv": paired}


def run(validation, draw, lookup, refs, root, first, published):
    source.private(root)
    source.locked(validation / "graded.json", source.DEVELOPMENT)
    hist = root / "paired_fallback"
    if any(
        digest(p / "all/done.json") != v
        for p, v in ((hist, BASE), (draw, source.DRAW), (lookup, source.LOOK))
    ):
        raise ValueError("Changed archive")
    _, df = source.inputs(draw, "all", "project_stitch_addresses")
    m, lf = source.inputs(lookup, "all", "grade_stitch_addresses")
    a, af = source.inputs(hist, "all", "paired_fallback")
    if (
        a["draw"] != source.DRAW
        or a["lookup"] != source.LOOK
        or a["validation"] != source.DEVELOPMENT
        or m["refs"] != digest(refs)
        or m["transfer"] != digest(Path("sewable/eval/sewability.py"))
        or a["checker"] != digest(Path("sewable/check/t2_seams.py"))
    ):
        raise ValueError("Protocol drift")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(SPEC),
        "helpers": {
            **a["helpers"],
            **signature(
                ("paired_fallback", "score_stitch_program", "compare_vertex_transfer")
            ),
        },
        "validation": source.DEVELOPMENT,
        "draw": source.DRAW,
        "lookup": source.LOOK,
        "baseline": BASE,
        "checker": a["checker"],
        "transfer": m["transfer"],
        "metrics": digest(Path("sewable/eval/metrics.py")),
    }
    out = root / "paired_target_order"
    if published:
        prev, idx = source.inputs(out, "all", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Changed study")
        rows = [source.case(out, idx, i) for i in range(1, 501)]
        for r in rows:
            name = f"case_{r['rank']:03d}.json"
            if (
                r["input"] != [df[name], lf[name], af[name]]
                or r["original"] != source.case(hist, af, r["rank"])["scores"]
            ):
                raise ValueError("Mismatched inputs")
        for name, t in tables(rows).items():
            if (
                source.render(t) != (out / "all" / name).read_bytes()
                or source.render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale tables")
        print("Verified 500 development pairs")
        return
    data, text = source.predictions(validation)
    ranks = source.PILOT if first else range(1, 501)
    truth = source.references([data["cases"][i - 1] for i in ranks], "val", refs)
    rows = []
    for i in ranks:
        name = f"case_{i:03d}.json"
        d = source.case(draw, df, i)
        old = source.case(lookup, lf, i)
        base = source.case(hist, af, i)
        prompt = data["cases"][i - 1]
        if (
            d["design"] != prompt["design_id"]
            or old["input"] != df[name]
            or base["input"] != [df[name], lf[name]]
        ):
            raise ValueError("Unpaired outputs")
        gt = source.reference(truth[prompt["garment_id"]])
        orig = base["scores"]
        rev = {}
        for arm in source.ARMS:
            rev.update(evaluate(d, old, gt, arm, text[arm][i - 1], orig))
        rows.append(
            {
                "rank": i,
                "input": [df[name], lf[name], af[name]],
                "original": orig,
                "reverse": rev,
            }
        )
        if i % 25 == 0:
            print(i, flush=True)
    source.tables([{"scores": r["original"]} for r in rows])
    source.seal(out, stamp, rows, first, tables(rows))
    print(digest(out / ("first" if first else "all") / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "draw", "lookup", "refs", "root"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
