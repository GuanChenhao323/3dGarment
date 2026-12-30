"""Exact within-shape order averages on paired validation predictions."""

import argparse
from functools import cache
from pathlib import Path

import numpy as np
import paired_fallback as source
from predict_stitch_program import digest
from seam_fragments import signature

from experiments.structure.panel_permutations import bits, count_orders, domains
from sewable.check import t2_seams as t2
from sewable.eval import metrics
from sewable.eval.sewability import _intent_source, _relation_for, intent_transfer

BASE = "4b9544cf4136e9d2958297bd3c3d76dfb5346a8f6c8a4cff474307167477dac5"
KEYS = ("complete", "t2", "strict")
SPEC = Path("docs/paired-order-margins.md")


class SeamResult:
    valid = True

    def add(self, level, check, status, *args, **kwargs):
        if level != "T2":
            raise ValueError("Unexpected seam check")
        if status == "fail":
            self.valid = False


def passes(k, a, b, la, lb, c, ga):
    if c is not None and tuple(c.args["a"]) != ga:
        a, b, la, lb = b, a, lb, la
    kind = c.type if c is not None else "seam_equal"
    rec = {
        "stitch": k,
        "a": a,
        "b": b,
        "constraint": None,
        "source": "graph:derived",
        "type": kind,
        "params": c.args if c is not None else {},
        "intent_missing": False,
    }
    report = SeamResult()
    {"seam_equal": t2._seam_equal, "ease": t2._ease, "gather": t2._gather}[kind](
        report, rec, la, lb, t2.CheckConfig()
    )
    return report.valid


def decisions(p, target, graph, slots, group, names):
    # The extra singleton slot denotes every unassigned predicted panel.
    ref = {frozenset((tuple(s.a), tuple(s.b))): s for s in target.stitches}

    @cache
    def edges(name, x):
        return (
            metrics.match_edges(p.panels[name], target.panels[names[x]])
            if x < len(names)
            else {}
        )

    def mapped(edge, x):
        idx = edges(edge[0], x).get(edge[1])
        return None if idx is None else (names[x], idx)

    for k, s in enumerate(p.stitches):
        a, b = tuple(s.a), tuple(s.b)
        i, j = slots.get(a[0], len(names)), slots.get(b[0], len(names))
        options = {}
        for x in bits(group[i]):
            ga = mapped(a, x)
            for y in bits(group[j]):
                if (i == j) != (x == y):
                    continue
                gb = mapped(b, y)
                match = ref.get(frozenset((ga, gb)))
                c = _relation_for(graph, ga, gb) if match is not None else None
                if c is not None and _intent_source(c, match) != "declared":
                    c = None
                options[x, y] = (c, ga)
        yield k, a, b, i, j, options


def count_grade(q, group, seams, same_count, total, verify):
    # Four conjunctions suffice, including exclusion of entirely unmatched passes.
    criteria = {key: [] for key in ("complete", "local", "none", "strict")}
    for k, a, b, i, j, options in seams:
        la, lb = q.edge(a).length(), q.edge(b).length()
        matched = {pair for pair, (c, _) in options.items() if c is not None}
        valid = {
            pair for pair, (c, ga) in options.items() if passes(k, a, b, la, lb, c, ga)
        }
        for key, allowed in (
            ("complete", matched),
            ("local", valid),
            ("none", valid - matched),
            ("strict", valid & matched),
        ):
            if len(allowed) != len(options):
                criteria[key].append((i, j, allowed))

    def outcome(perm):
        ok = {
            key: all((perm[i], perm[j]) in allowed for i, j, allowed in rows)
            for key, rows in criteria.items()
        }
        return {
            "complete": int(same_count and ok["complete"]),
            "t2": int(ok["local"] and not ok["none"]),
            "strict": int(same_count and ok["strict"]),
        }

    for perm, expected in verify:
        if outcome(perm) != {f: expected[f] for f in KEYS}:
            raise ValueError("Independent transfer or seam grade disagrees")

    def number(key):
        return count_orders(group, criteria[key]) if criteria[key] else total

    scores = {
        "complete": number("complete") if same_count else 0,
        "t2": number("local") - number("none"),
        "strict": number("strict") if same_count else 0,
    }
    for perm, _ in verify:
        for f, passes_one in outcome(perm).items():
            if not passes_one <= scores[f] <= total - 1 + passes_one:
                raise ValueError("Impossible count")
    return scores


def evaluate(d, old, truth, arm, text, original, group, total, names, pilot):
    item = d["drawings"][arm]
    controls = {arm + "_" + k: original[arm + "_" + k] for k in source.ARMS[arm]}
    fixed = {key: {f: v[f] * total for f in KEYS} for key, v in controls.items()}
    if total == 1:
        return fixed
    try:
        p = source.parse_output(text, arm)[0]
    except source.ERRORS as exc:
        if item != {"invalid": str(exc)} or not all(
            v["rejected"] for v in controls.values()
        ):
            raise ValueError("Changed rejection") from exc
        return fixed
    target, graph = truth
    _, info = intent_transfer(p, target, graph)
    keys = {source.pair(s.a, s.b) for s in p.stitches}
    if (
        info["n_declared"]
        or info["per_stitch"] != old["proof"][arm]["initial"]
        or len(keys) != len(p.stitches)
        or any(v["structural"] or v["rejected"] for v in controls.values())
    ):
        raise ValueError("Initial transfer drift")
    slots = {pn: names.index(gn) for pn, gn, _ in info["matching"]["pairs"]}
    seams = list(decisions(p, target, graph, slots, group, names))
    if pilot:
        rev = [list(bits(m))[::-1][list(bits(m)).index(i)] for i, m in enumerate(group)]
        match = {"pairs": [(pn, names[rev[j]], 0.0) for pn, j in slots.items()]}
        g, test = intent_transfer(p, target, graph, matching=match)
        matched = {source.pair(*op[1:3]) for op in source.matched_ops(g)}
        if test["n_gt_match"] != len(matched):
            raise ValueError("Repeated seam")
        complete = int(0 < len(keys) == len(matched) == len(target.stitches))
    result = {}
    for k in source.ARMS[arm]:
        key = arm + "_" + k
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
        verify = [(range(len(group)), controls[key])]
        if pilot:
            grade = source.score(q, g, matched, keys)
            verify.append(
                (
                    rev,
                    {
                        "complete": complete,
                        "t2": grade["t2"],
                        "strict": complete * grade["t2"],
                    },
                )
            )
        result[key] = count_grade(
            q, group, seams, 0 < len(keys) == len(target.stitches), total, verify
        )
    return result


def tables(rows):
    scores = []
    contrasts = []
    rng = np.random.default_rng(327)
    n = len(rows)
    idx = rng.integers(n, size=(10000, n), dtype=np.int32)

    def ppm(x):
        return round(1e6 * x)

    for f in KEYS:
        expected = {
            k: np.array([r["counts"][k][f] / r["total"] for r in rows])
            for k in sorted(rows[0]["original"])
        }
        for k, v in expected.items():
            stats = {
                "method": k,
                "metric": f,
                "n": n,
                "rejected": sum(r["original"][k]["rejected"] for r in rows),
                "duplicate": sum(r["total"] > 1 for r in rows),
                "original": sum(r["original"][k][f] for r in rows),
                "always": sum(r["counts"][k][f] == r["total"] for r in rows),
                "sometimes": sum(0 < r["counts"][k][f] < r["total"] for r in rows),
                "never": sum(r["counts"][k][f] == 0 for r in rows),
                "mean_ppm": ppm(v.mean()),
            }
            scores.append(stats)
            if k != source.PRED:
                diff = expected[source.PRED] - v
                lo, hi = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
                contrasts.append(
                    {
                        "control": k,
                        "metric": f,
                        "n": n,
                        "orig_net": sum(
                            r["original"][source.PRED][f] - r["original"][k][f]
                            for r in rows
                        ),
                        "diff_ppm": ppm(diff.mean()),
                        "lo_ppm": ppm(lo),
                        "hi_ppm": ppm(hi),
                    }
                )
    return {
        "paired_margin_scores.csv": scores,
        "paired_margin_contrasts.csv": contrasts,
    }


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
        "counter": digest(Path("experiments/structure/panel_permutations.py")),
        "metrics": digest(Path("sewable/eval/metrics.py")),
    }
    out = root / "paired_order_margins"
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
        samples = metrics._geoms(gt[0], 2.0, "centroid")
        names = [g.name for g in samples]
        group = domains([tuple(map(tuple, g.samples)) for g in samples] + [None])
        total = count_orders(group, [])
        counts = {}
        for arm in source.ARMS:
            counts.update(
                evaluate(
                    d,
                    old,
                    gt,
                    arm,
                    text[arm][i - 1],
                    orig,
                    group,
                    total,
                    names,
                    i in source.PILOT,
                )
            )
        rows.append(
            {
                "rank": i,
                "input": [df[name], lf[name], af[name]],
                "original": orig,
                "counts": counts,
                "total": total,
            }
        )
        if i % 25 == 0:
            print(i, flush=True)
    source.tables([{"scores": r["original"]} for r in rows])
    print(
        "nontrivial",
        sum(r["total"] > 1 for r in rows),
        "max orders",
        max(r["total"] for r in rows),
        flush=True,
    )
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
