"""Independent fixed-address adjudication of sealed posterior decisions."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_simultaneous import score
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_shortening_decision import POLICIES
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from seam_scale_conflicts import loss

from sewable.gen.stitch_program import compact, expand


def inspect(item, free, refs, baseline, orig):
    audit = score(item, refs, free["drawing"].get("geometry"))
    if orig is not None and audit != orig:
        raise ValueError("Changed median solve")
    metrics = dict.fromkeys(
        (
            "changed",
            "own",
            "direct",
            "hit",
            "error_um",
            "bound_ppm",
            "failed",
            "severe",
            "fixed",
            "harmed",
            "moved_um",
            "gathers",
        ),
        0,
    )
    metrics["rejected"] = audit["rejected"]
    if audit["rejected"]:
        metrics["failed"] = len(refs)
        metrics["harmed"] = sum(not x for x in baseline)
        return {"audit": audit, "metrics": metrics, "details": []}
    obj = item["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    q = restore(p, **item["solution"]["step"])
    ops = expand(obj, item["rules"])
    ix = {pair(*s[:2]): j for j, s in enumerate(obj["stitches"])}
    metrics.update(
        own=sum(audit["final"]["own"]),
        moved_um=audit["shift_um"],
        gathers=sum(bool(x) for x in item["rules"]),
    )
    details = []
    for ref, bad, old in zip(refs, audit["final"]["ref"], baseline, strict=True):
        key = pair(*ref[1:3])
        j = ix[key]
        op = ops[j]
        if key != pair(*op[1:3]):
            raise ValueError("Misordered operators")
        metrics["failed"] += bad
        metrics["fixed"] += int(old and not bad)
        metrics["harmed"] += int(bad and not old)
        z = loss(key, [op, ref], [q.edge(x).length() for x in key])
        if not bad and not metrics["own"] and z > 1e-8:
            raise ValueError("Impossible positive bound")
        metrics["severe"] += int(z > 0.1 + 1e-9)
        rec = {"index": j, "fraction": z}
        if (
            ref[0] == op[0] == "gather"
            and tuple(ref[1]) == tuple(op[1])
            and abs(ref[3] - 1.1) > 1e-6
        ):
            s = obj["stitches"][j][:2]
            d = free["before"][j][s.index(ref[1])]
            lengths = [free["before"][j][s.index(list(x))] for x in key]
            e = d * abs(1 / ref[3] - 1 / op[3])
            t = loss(key, [op, ref], lengths)
            metrics["direct"] += 1
            metrics["hit"] += int(e <= 3)
            metrics["error_um"] += round(1000 * e)
            metrics["bound_ppm"] += round(1e6 * t)
            rec.update(error=e, bound=t)
        details.append(rec)
    return {"audit": audit, "metrics": metrics, "details": details}


def grade(d, a, b, v):
    anchor = b["proof"]["late"]["initial"]
    refs = anchor["ops"] if anchor else []
    original = a["results"]["joint_separate"]
    baseline = original.get("final", {}).get("ref", [])
    free = v["drafts"]["free"]
    results = {}
    cache = {}
    for k in POLICIES:
        owner = d["owners"][k]
        entry = d["entries"][owner]
        if owner not in cache:
            cache[owner] = inspect(
                entry, free, refs, baseline, original if k == "median" else None
            )
        rec = cache[owner]
        m = rec["metrics"]
        m["changed"] = sum(
            x != y
            for x, y in zip(
                entry["rules"], d["entries"]["median"]["rules"], strict=True
            )
        )
        m["complete_failed"] = int(
            b["scores"]["late"]["raw_complete"] and (m["failed"] or m["rejected"]) > 0
        )
        results[k] = rec
    return {
        "unseen": a["unseen"],
        "complete": b["scores"]["late"]["raw_complete"],
        "pinned": len(refs),
        "results": results,
    }


def tables(rows):
    scores = []
    pairs = []
    for tag in ("all", "unseen", "complete"):
        g = [r for r in rows if tag == "all" or r[tag]]
        n = len(g)
        if not n:
            continue
        weights = np.random.default_rng(1212).multinomial(n, [1 / n] * n, size=10000)
        out = {}
        for k in POLICIES:
            z = [r["results"][k]["metrics"] for r in g]
            data = {f: np.array([x[f] for x in z], dtype=np.int64) for f in z[0]}
            out[k] = data
            scores.append(
                dict(
                    support=tag,
                    method=k,
                    n=n,
                    pinned=sum(r["pinned"] for r in g),
                    complete=sum(r["complete"] for r in g),
                    **{f: int(x.sum()) for f, x in data.items()},
                )
            )
            if k == "median":
                continue
            for metric in (
                "failed",
                "severe",
                "complete_failed",
                "hit",
                "bound_ppm",
                "error_um",
            ):
                diff = data[metric] - out["median"][metric]
                divisor = (
                    data["direct"]
                    if metric in ("hit", "error_um", "bound_ppm")
                    else np.ones(n, dtype=int)
                )
                if not divisor.sum():
                    continue
                scale = 1 if metric in ("error_um", "bound_ppm") else 10**6
                den = weights @ divisor
                ci = np.quantile(
                    (weights[den > 0] @ diff) * scale / den[den > 0], [0.025, 0.975]
                )
                pairs.append(
                    {
                        "support": tag,
                        "method": k,
                        "control": "median",
                        "metric": metric,
                        "n": n,
                        "higher": int(sum(diff > 0)),
                        "lower": int(sum(diff < 0)),
                        "same": int(sum(diff == 0)),
                        "denominator": int(divisor.sum()),
                        "resamples": int(sum(den > 0)),
                        "delta": round(diff.sum() * scale / divisor.sum()),
                        "lo": round(ci[0]),
                        "hi": round(ci[1]),
                    }
                )
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(vec, base, root, first):
    part = "first" if first else "all"
    out = root / "decision_grade"
    sources = (root / "decision", root / "audit", base, vec)
    names = (
        "draw_shortening_decision",
        "audit_simultaneous",
        "grade_panel_vectors",
        "draw_panel_vectors",
    )
    meta, ff = zip(
        *(
            inputs(p, part if i == 0 else "all", s)
            for i, (p, s) in enumerate(zip(sources, names, strict=True))
        ),
        strict=True,
    )
    if (
        meta[0]["inputs"][0] != digest(vec / "all/done.json")
        or meta[0]["inputs"][3] != meta[1]["draw"]
        or meta[1]["baseline"] != digest(base / "all/done.json")
        or not root.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Unexpected sources")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": [digest(p / "protocol.json") for p in sources],
            "helpers": {
                **meta[0]["helpers"],
                **signature(
                    (
                        *names,
                        "compare_visible_repairs",
                        "seam_scale_conflicts",
                        "local_request_conflict",
                        "solve_local_seam_graph",
                    )
                ),
            },
            "modules": meta[0]["modules"],
        },
    )
    stamp = digest(out / "protocol.json")
    saved = {}
    rows = []
    old = None if first else inputs(out, "first", "grade_shortening_decision")[1]
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        sig = [f[name] for f in ff]
        d, a, b, v = [checked(p, f, i) for p, f in zip(sources, ff, strict=True)]
        if (
            d["input"][0] != sig[3]
            or d["input"][3] != a["input"]
            or b["input"] != sig[3]
        ):
            raise ValueError("Misaligned rows")
        row = json.loads(
            compact(dict(source=stamp, rank=i, input=sig, **grade(d, a, b, v)))
        )
        if old and i <= 8 and row != checked(out, old, i):
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 100 == 0:
            print("graded", i, flush=True)
    if not first and (
        sum(r["pinned"] for r in rows) != 8983
        or sum(r["unseen"] for r in rows) != 111
        or sum(r["complete"] for r in rows) != 181
    ):
        raise ValueError("Changed cohort")
    finish(out, part, saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("vec", "base", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
