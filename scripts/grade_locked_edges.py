"""Grade pinned edits against transferred declarations at the raw addresses."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from locked_edge_response import ARMS, MIN, PLAN, READERS, STEP, freeze, role
from paired_controls import references
from paired_program_peers import DEVELOPMENT, archive
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual, vertices
from summarize_visual_mates import interval
from trace_paired_policy_disagreement import LOOK, study

from sewable.check.config import CheckConfig
from sewable.check.report import Report
from sewable.check.t1_cut import check_t1
from sewable.core.pattern import Pattern
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact
from sewable.solver.solve import _degenerate_edges

FIELDS = ("blocked", "limited", "target", "harm", "broken", "cut", "success")
LOCK = "8afcaa5bb74b2526fa3be89cd6dbf798a808d636932199fd6c926f4af87b5a4e"


def cut_failure(p, memo):
    # T1 treats panels independently. Reuse only an identical panel and coordinates
    # within one parent. Every other part of the pattern stays unchanged.
    for k, pan in p.panels.items():
        key = (k, pan.vertices.tobytes())
        if key not in memo:
            report = Report(p.name)
            check_t1(Pattern(p.name, {k: pan}, []), report, CheckConfig())
            memo[key] = bool(report.failures("T1"))
        if memo[key]:
            return True
    return False


def measure(q, key, oracle, good, memo):
    ok = {k for k, op in oracle.items() if residual(q, op) <= 3.0}
    harmed = good - ok - {key}
    cut = cut_failure(q, memo)
    return {
        "target": int(key in ok),
        "harm": int(bool(harmed)),
        "broken": len(harmed),
        "cut": int(cut),
        "success": int(key in ok and not cut and not harmed),
    }


def restore(p, a, b, change, moves, fixed):
    q = p.copy()
    allowed = set(vertices(p, a) + vertices(p, b)) - fixed
    touched = set()
    for k, i, v in moves:
        if (
            (k, i) not in allowed
            or (k, i) in touched
            or not np.isfinite(v).all()
            or abs(p.panels[k].vertices[i] - v).sum() > 10.00001
        ):
            raise ValueError("Invalid update")
        touched.add((k, i))
        q.panels[k].vertices[i] = v
    for k in {a[0], b[0]}:
        q.panels[k].sync_edges()
    if (
        _degenerate_edges(q, MIN, p)
        or abs(q.edge(a).length() - p.edge(a).length() - change) > 0.001
    ):
        raise ValueError("Invalid edit")
    return q


def evaluate(p, key, entry, j, oracle, good, memo, fixed):
    a, b = key if j < 2 else key[::-1]
    change = STEP[j % 2]
    results = {}
    seen = {}
    pins = None
    for k in READERS:
        z = entry.get("results", {}).get(k)
        if z is None or z["status"] == "degenerate":
            if (z is None) == (entry["status"] == "hit"):
                raise ValueError("Missing edit")
            results[k] = {**dict.fromkeys(FIELDS, 0), "blocked": 1}
            continue
        moves = z["moves"]
        held = [m for m in moves if tuple(m[:2]) in vertices(p, a)]
        if pins is None:
            pins = held
        if pins != held or k == "hold" and held != moves:
            raise ValueError("Reader changed locked endpoint")
        code = compact(moves)
        if code not in seen:
            q = restore(p, a, b, change, moves, fixed)
            seen[code] = q.edge(b).length(), measure(q, key, oracle, good, memo)
        length, score = seen[code]
        if z["status"] == "hit" and abs(length - z["target"]) > 0.001:
            raise ValueError("Incorrect response")
        results[k] = {"blocked": 0, "limited": int(z["status"] != "hit"), **score}
    return results


def grade(text, arm, log, old, ref):
    summary = {
        "rejected": int(log["rejected"]),
        "n": log["n"],
        "conflicts": len(log["trials"]),
        "matched": 0,
        "valid": 0,
        "trial": [],
    }
    control = old["results"][arm + "_equal"]
    if (
        summary["rejected"] != control["generation_rejected"]
        or log["n"] != control["n_pred"]
    ):
        raise ValueError("Rejection drift")
    if not log["trials"]:
        return summary
    p = parse_output(text, arm)[0]
    mapping, info = intent_transfer(p, *ref)
    if info["per_stitch"] != old["proof"][arm]["initial"] or info["n_declared"]:
        raise ValueError("Changed match")
    oracle = {pair(*op[1:3]): op for op in matched_ops(mapping)}
    if len(oracle) != control["matched"]:
        raise ValueError("Wrong match count")
    good = {k for k, op in oracle.items() if residual(p, op) <= 3.0}
    memo = {}
    fixed = freeze(p)
    keys = sorted(pair(s.a, s.b) for s in p.stitches)
    for z in log["trials"]:
        key = keys[z["index"]]
        ops = z["ops"]
        if any(pair(*v[1:3]) != key for v in ops.values()) or len(z["edits"]) != 4:
            raise ValueError("Wrong seam")
        if key not in oracle:
            continue
        op = oracle[key]
        hit = {k: int(role(v) == role(op)) for k, v in ops.items()}
        if sum(hit.values()) > 1:
            raise ValueError("Both roles correct on disagreement")
        summary["matched"] += 1
        summary["valid"] += int(key in good)
        summary["trial"].append(
            {
                "index": z["index"],
                "kind": op[0],
                "hit": hit,
                "valid": key in good,
                "edits": [
                    evaluate(p, key, e, j, oracle, good, memo, fixed)
                    for j, e in enumerate(z["edits"])
                ],
            }
        )
    return summary


def tables(rows):
    sizes = []
    scores = []
    pairs = []
    for arm in ARMS:
        group = [r[arm] for r in rows]
        sizes.append(
            {
                "arm": arm,
                "n": len(rows),
                **{
                    k: sum(t[k] for t in group)
                    for k in ("rejected", "n", "conflicts", "matched", "valid")
                },
                **{
                    k + "_designs": sum(t[k] > 0 for t in group)
                    for k in ("conflicts", "matched", "valid")
                },
            }
        )
        for subset in (
            "valid",
            "matched",
            "seam_equal",
            "ease",
            "gather",
            "model_only",
            "lookup_only",
            "neither",
        ):

            def include(t, subset=subset):
                if subset == "matched":
                    return True
                if not t["valid"]:
                    return False
                who = next((k + "_only" for k, v in t["hit"].items() if v), "neither")
                return subset in ("valid", t["kind"], who)

            seq = [[t for t in v["trial"] if include(t)] for v in group]
            n = sum(map(len, seq))
            count = sum(bool(r) for r in seq)
            if not count:
                continue
            per = {}
            for k in READERS:
                per[k] = np.array(
                    [
                        [sum(e[k][f] for t in v for e in t["edits"]) for f in FIELDS]
                        for v in seq
                    ]
                )
                totals = dict(zip(FIELDS, per[k].sum(0).tolist(), strict=True))
                scores.append(
                    {
                        "arm": arm,
                        "subset": subset,
                        "reader": k,
                        "designs": count,
                        "seams": n,
                        "edits": 4 * n,
                        "role_hits": sum(
                            t["hit"].get(
                                k, int(k == "equal" and t["kind"] == "seam_equal")
                            )
                            for v in seq
                            for t in v
                        ),
                        **totals,
                    }
                )
            if subset not in ("valid", "matched"):
                continue
            den = np.asarray([4 * len(v) for v in seq])
            for k in READERS[:-1]:
                for f in ("success", "target", "harm"):
                    j = FIELDS.index(f)
                    raw = per["model"][:, j] - per[k][:, j]
                    avg = raw[den > 0] / den[den > 0]
                    delta = [
                        e["model"][f] - e[k][f]
                        for v in seq
                        for t in v
                        for e in t["edits"]
                    ]
                    mean, lo, hi = interval(avg[:, None])[0].tolist()
                    pairs.append(
                        {
                            "arm": arm,
                            "subset": subset,
                            "control": k,
                            "metric": f,
                            "designs": count,
                            "edits": 4 * n,
                            "edit_gain": delta.count(1),
                            "edit_loss": delta.count(-1),
                            "design_gain": int((raw > 0).sum()),
                            "design_loss": int((raw < 0).sum()),
                            "ppm": mean,
                            "lo": lo,
                            "hi": hi,
                            "population_ppm": round(
                                1e6 * float(avg.sum()) / len(group)
                            ),
                        }
                    )
    return {
        "locked_inventory.csv": sizes,
        "locked_scores.csv": scores,
        "locked_pairs.csv": pairs,
    }


def gates(t):
    a = {
        (r["arm"], r["control"]): r
        for r in t["locked_pairs.csv"]
        if r["subset"] == "valid" and r["metric"] == "success"
    }
    h = {
        r["reader"]: r["harm"]
        for r in t["locked_scores.csv"]
        if r["arm"] == "program" and r["subset"] == "valid"
    }
    return (
        a["program", "lookup"]["lo"] > 0
        and a["program", "ratio"]["ppm"] > 0
        and h["model"] <= h["lookup"],
        a["geometry", "lookup"]["ppm"] > 0,
    )


def run(val, refs, draw, look, root, first, published):
    cases, texts, seal = answers(val.parent / "paired", val, False)
    cohort, old, df, lf = study(val, refs, draw, look)
    src = root / "locked_responses"
    meta, idx = inputs(src, "all", "locked_edge_response")
    if not (
        cases == cohort
        and seal == DEVELOPMENT
        and texts["program"] == old
        and digest(src / "all/done.json") == LOCK
        and meta["plan"] == digest(PLAN)
    ):
        raise ValueError("Changed archive")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": [LOCK, LOOK],
        "refs": digest(refs),
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "locked_edge_response",
                    "trace_paired_policy_disagreement",
                    "paired_controls",
                    "summarize_visual_mates",
                )
            ),
        },
        "checker": [
            digest(Path("sewable/check") / k)
            for k in ("seamline.py", "t1_cut.py", "config.py")
        ],
    }
    out = root / "locked_grades"
    if published:
        other, files = inputs(out, "all", Path(__file__).stem)
        records = [checked(out, files, i) for i in range(1, 501)]
        if stamp != other or any(
            r["input"] != [idx[f"case_{i:03d}.json"], lf[f"case_{i:03d}.json"]]
            for i, r in enumerate(records, 1)
        ):
            raise ValueError("Changed grade")
    else:
        targets = references(cases[:8] if first else cases, "val", refs)

        def one(i, name):
            row = checked(src, idx, i)
            prev = checked(look, lf, i)
            if row["input"][0] != df[name] or prev["input"] != df[name]:
                raise ValueError("Different drawing")
            ref = reference(targets[cases[i - 1]["garment_id"]])
            return {
                "input": [idx[name], lf[name]],
                **{k: grade(texts[k][i - 1], k, row[k], prev, ref) for k in ARMS},
            }

        records = archive(out, stamp, first, one, tables)
    if not first:
        t = tables(records)
        for k, v in t.items():
            p = out / "all" / k
            if (
                p.read_bytes() != render(v)
                or published
                and p.read_bytes() != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed summary")
            print(k, digest(p))
        print(gates(t))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "look", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
