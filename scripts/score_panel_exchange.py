"""Fixed named drawing replay with and without panel exchange, then independent assessment."""

import argparse
import time
from pathlib import Path

import numpy as np
from audit_conditioned_use import ARM_METRICS, BASE, TREAT, inspect, load_study
from exchange_panels import exchange
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import audit
from replay_t2_sources import verify
from score_coupled_images import cohort
from score_given_incidence import bad
from score_stitch_program import parse_output, reference
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact


def apply(raw, vertices):
    p = raw.copy()
    for k, v in vertices.items():
        p.panels[k].vertices[:] = v
        p.panels[k].sync_edges()
    return p


def propose(obj, codes, program_vertices, equal_vertices):
    p, ops, reason = parse_output(compact({**obj, "relations": codes}), "program")
    if reason or ops is None:
        raise ValueError("No program")
    program = apply(p, program_vertices)
    donor = apply(p, equal_vertices)
    start = time.perf_counter()
    q, selected, gain = exchange(p, program, donor, ops)
    elapsed = round((time.perf_counter() - start) * 1e6)
    return q, selected, gain, elapsed


def evaluate(root, i, inputs, ref):
    drawing, rules, _ = inputs
    name = f"case_{i:03d}.json"
    old = read(root / "old" / name)
    trace = old["trace"]
    q, names, gain, elapsed = propose(
        drawing["geometry"],
        rules[TREAT],
        trace[TREAT]["vertices"],
        trace[BASE]["vertices"],
    )
    original = inspect(root, i, *inputs)
    if not original["comparable"]:
        raise ValueError("Need both candidates")
    result = {
        "rank": i,
        "unseen": original["unseen"],
        "source": original["source"],
        "panels": names,
        "time_us": elapsed,
        "gain": gain,
        "original": original["scores"][TREAT],
        "equal": original["scores"][BASE],
    }
    result.update(fixed=0, harmed=0, recovered=0, escaped=0)
    if not names:
        if gain:
            raise ValueError("Phantom improvement")
        return {**result, "new": result["original"]}
    if gain < 1:
        raise ValueError("No gain")
    ops = trace["oracle"]
    gt, truth = reference(ref)
    base = next(r for r in old["rows"] if r["method"] == TREAT)
    newbad = bad(q, ops)
    before = set(trace[TREAT]["bad"])
    eq = set(trace[BASE]["bad"])
    impact = before - newbad
    harm = newbad - before
    t2, _, cut, _ = verify(q, ops)
    if cut > base["t1_fail"]:
        raise ValueError("New cut failure")
    post, follow = audit(q, gt, truth, trace["correspondence"])
    complete = base["complete"]
    directed = int(complete and not newbad)
    t2 = t2 * int(bool(ops))
    metrics = {
        "t2": t2,
        "strict": t2 * complete,
        "directed": directed,
        "stable_cut": int(
            directed
            and post["post_directed"]
            and post["same_match"] == len(ops)
            and not cut
        ),
        "iou_ppm": post["iou_ppm"],
        "f1_ppm": post["f1_ppm"],
    }
    result.update(
        fixed=len(impact),
        harmed=len(harm),
        recovered=len(impact - eq),
        escaped=len(harm & eq),
        new=metrics,
        vertices={k: q.panels[k].vertices.tolist() for k in names},
        bad=sorted(newbad),
        remap=follow,
    )
    return result


def summarize(data):
    sums = []
    effects = []
    for s in ("total", "seen", "unseen"):
        part = [r for r in data if s == "total" or r["unseen"] == int(s == "unseen")]
        if not part:
            continue
        n = len(part)
        row = {
            "support": s,
            "n": n,
            "changed": sum(bool(r["panels"]) for r in part),
            "panels": sum(len(r["panels"]) for r in part),
            **{
                k: sum(r[k] for r in part)
                for k in ("gain", "fixed", "harmed", "recovered", "escaped")
            },
            "median_us": round(np.median([r["time_us"] for r in part])),
        }
        sums.append(row)
        for source in ("original", "equal"):
            a, b = (
                np.array([[r[m][k] for k in ARM_METRICS] for r in part])
                for m in ("new", source)
            )
            d = a - b
            units = [1e6 if k.endswith("_ppm") else 1 for k in ARM_METRICS]
            for k, x, y, v, (avg, lo, hi) in zip(
                ARM_METRICS, a.T, b.T, d.T, interval(d / units), strict=True
            ):
                metric = np.mean if k.endswith("_ppm") else np.sum
                effects.append(
                    {
                        "support": s,
                        "n": n,
                        "control": source,
                        "metric": k,
                        "new": round(metric(x)),
                        "old": round(metric(y)),
                        "higher": int((v > 0).sum()),
                        "lower": int((v < 0).sum()),
                        "tied": int((v == 0).sum()),
                        "diff_ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return sums, effects


def run(paired, refs, root, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()) or read(
        root / "old/protocol.json"
    )["paired"] != digest(paired / "paired.json"):
        raise ValueError("Study path")
    sources = load_study(root)
    cases = cohort(paired, refs)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "input": digest(root / "shape/protocol.json"),
            "refs": digest(refs),
            "helpers": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "exchange_panels",
                    "replay_t2_sources",
                    "audit_conditioned_use",
                    "audit_program_use",
                    "guard_cut_geometry",
                    "rematch_coupled_images",
                )
            },
        },
    )
    rows = []
    for i, inputs in enumerate(sources[:8] if first else sources, 1):
        path = out / f"case_{i:03d}.json"
        if not path.exists():
            record_json(path, evaluate(root, i, inputs, cases[i - 1]))
        row = read(path)
        if row["rank"] != i or row["source"] != digest(root / "shape" / path.name):
            raise ValueError("Resume mismatch")
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    totals, effects = summarize(rows)
    d = out / ("first" if first else "all")
    d.mkdir(exist_ok=False)
    write(d / "summary.csv", totals)
    write(d / "paired.csv", effects)
    print("complete", len(rows), len(totals), len(effects))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
