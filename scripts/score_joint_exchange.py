"""Replicate the frozen panel exchange on a second trained image generator."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from audit_conditioned_use import BASE, TREAT
from compare_visible_repairs import pair
from exchange_panels import exchange
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import audit
from replay_t2_sources import read_inputs, verify
from score_coupled_images import cohort, displacement
from score_given_incidence import bad
from score_panel_exchange import apply, summarize
from score_stitch_program import parse_output, reference
from solve_local_seam_graph import solve_local
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact


def solve(obj, codes):
    raw, ops, reason = parse_output(compact({**obj, "relations": codes}), "program")
    if reason or ops is None:
        raise ValueError("Invalid program")
    plain = [["seam_equal", *p] for p in sorted(pair(s.a, s.b) for s in raw.stitches)]
    start = perf_counter()
    base = solve_local(raw, ops)
    t1 = perf_counter()
    donor = solve_local(raw, plain)
    t2 = perf_counter()
    q, names, gain = exchange(raw, base, donor, ops)
    t3 = perf_counter()
    return (
        raw,
        base,
        donor,
        q,
        names,
        gain,
        [round(1e6 * x) for x in (t1 - start, t2 - t1, t3 - t2, t3 - start)],
    )


def evaluate(source, ref, candidate):
    raw, base, donor, q, names, gain, times = candidate
    detail = source["audit"]["program"]
    if detail["outcome"] == "shared":
        detail = source["audit"]["geometry"]
    original = detail["base"]
    trace = original["trace"]
    rows = {r["method"]: r for r in original["rows"]}
    metrics = {}
    for m, node in ((TREAT, base), (BASE, donor)):
        status = source["program"]["independent_" + m]
        if (
            not status["valid"]
            or displacement(node, apply(raw, trace[m]["vertices"])) > 1e-7
        ):
            raise ValueError("Projection differs from archive")
        metrics[m] = {**status, "strict": rows[m]["strict"]}
    result = {
        "rank": source["rank"],
        "unseen": source["unseen"],
        "original": metrics[TREAT],
        "equal": metrics[BASE],
        "panels": names,
        "gain": gain,
        "time_us": times[2],
        "times": times,
        "fixed": 0,
        "harmed": 0,
        "recovered": 0,
        "escaped": 0,
    }
    if not names:
        if gain:
            raise ValueError("Unexpected gain")
        return {**result, "new": metrics[TREAT]}
    if gain < 1:
        raise ValueError("Unexpected change")
    oracle = trace["oracle"]
    before = set(trace[TREAT]["bad"])
    eq = set(trace[BASE]["bad"])
    if before != bad(base, oracle) or eq != bad(donor, oracle):
        raise ValueError("Changed residuals")
    after = bad(q, oracle)
    t2, _, cut, _ = verify(q, oracle)
    if cut > rows[TREAT]["t1_fail"]:
        raise ValueError("Introduced cut problem")
    t2 *= int(bool(oracle))
    complete = rows[TREAT]["complete"]
    directed = int(complete and not after)
    gt, truth = reference(ref)
    post, remap = audit(q, gt, truth, trace["correspondence"])
    new = {
        "t2": t2,
        "strict": t2 * complete,
        "directed": directed,
        "stable_cut": int(
            directed
            and post["post_directed"]
            and post["same_match"] == len(oracle)
            and not cut
        ),
        "iou_ppm": post["iou_ppm"],
        "f1_ppm": post["f1_ppm"],
    }
    return {
        **result,
        "fixed": len(before - after),
        "harmed": len(after - before),
        "recovered": len((before - after) - eq),
        "escaped": len((after - before) & eq),
        "new": new,
        "bad": sorted(after),
        "vertices": {k: q.panels[k].vertices.tolist() for k in names},
        "remap": remap,
    }


def run(paired, refs, study, out, first):
    grade = study / "evaluation"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or read(grade / "protocol.json")["refs"] != digest(refs)
        or read(study / "program/protocol.json")["paired"]
        != digest(paired / "paired.json")
    ):
        raise ValueError("Wrong split")
    tables, n = read_inputs("joint", study, grade, first)
    cases = cohort(paired, refs)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "input": digest(grade / "protocol.json"),
            "helpers": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "exchange_panels",
                    "score_panel_exchange",
                    "audit_conditioned_use",
                    "replay_t2_sources",
                    "guard_cut_geometry",
                    "rematch_coupled_images",
                )
            },
        },
    )
    data = []
    for i, (d, r) in enumerate(tables["program"][:n], 1):
        path = out / f"case_{i:03d}.json"
        src = grade / path.name
        h = digest(src)
        if not path.exists():
            if d["rank"] != i or r["rank"] != i:
                raise ValueError("Wrong order")
            candidate = solve(d["geometry"], r[TREAT])
            result = evaluate(read(src), cases[i - 1], candidate)
            record_json(path, {**result, "source": h})
        row = read(path)
        if row["rank"] != i or row["source"] != h:
            raise ValueError("Changed record")
        data.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    totals, paired_rows = summarize(data)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=False)
    write(folder / "summary.csv", totals)
    write(folder / "paired.csv", paired_rows)
    values = np.array([x["times"] for x in data])
    times = [
        {
            "step": k,
            "n": len(v),
            "median_us": round(float(np.median(v))),
            "p95_us": round(float(np.quantile(v, 0.95))),
            "below_second": int((v < 1000000).sum()),
        }
        for k, v in zip(
            ("program", "equal", "exchange", "total"), values.T, strict=True
        )
    ]
    write(folder / "timing.csv", times)
    print("complete", len(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "study", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
