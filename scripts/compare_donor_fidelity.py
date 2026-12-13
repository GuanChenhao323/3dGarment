"""Compare lengths on the original directed donor and receiver addresses."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_gather_regret import ARMS, TESTS
from predict_inverse_gather import prior
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

MODES = ("raw", *ARMS)


def addresses(p, trace):
    result = {}
    for j, (s, r) in enumerate(zip(p.stitches, trace["correspondence"], strict=True)):
        if r["stitch"] != j:
            raise ValueError("Changed order")
        if r["source"] != "gt_match":
            continue
        for k, g in zip((s.a, s.b), r["gt"], strict=True):
            if tuple(k) in result:
                raise ValueError("Nonunique edge")
            result[tuple(k)] = tuple(g)
    return result


def case(ref, d, old, law, pred, grade):
    drawing = d["independent"]["drawing"]
    if drawing["status"] != "ok":
        if grade["stats"]["median"]["valid"]:
            raise ValueError("Wrong rejection")
        return []
    obj = drawing["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    trace = old["proof"]["independent"]["initial"]
    mapping = addresses(p, trace)
    truth = {pair(*t[1:3]): t for t in trace["ops"]}
    ops = expand(obj, law["rules"]["median"])
    selected = []
    for v in ops:
        t = truth.get(pair(*v[1:3]))
        if t and v[0] == t[0] == "gather" and v[1] == t[1]:
            selected.append(t)
    if not selected:
        return []
    gt, graph = reference(ref)
    actual = {
        tuple(c.args["a"]): (tuple(c.args["b"]), c.args["r"])
        for c in graph.constraints
        if c.type == "gather"
    }
    solutions = {"median": law["solutions"]["median"], **pred["solutions"]}
    states = {"raw": p, **{k: restore(p, **solutions[k]["step"]) for k in ARMS}}
    result = []
    for t in selected:
        a, b = map(tuple, t[1:3])
        ga, gb = mapping[a], mapping[b]
        if actual[ga] != (gb, t[3]):
            raise ValueError("Changed reference or donor")
        target = [gt.edge(k).length() for k in (ga, gb)]
        diff = [
            [
                float(q.edge(k).length() - value)
                for k, value in zip((a, b), target, strict=True)
            ]
            for q in states.values()
        ]
        result.append({"modal": round(t[3], 5) == 1.1, "error": diff})
    if sum(not r["modal"] for r in result) != grade["local"]["median"]["eligible"]:
        raise ValueError("Changed cohort")
    return result


def summarize(rows, first):
    table = []
    pairs = []
    for modal in (False, True):
        data = [
            np.array([v["error"] for v in r["items"] if v["modal"] == modal])
            for r in rows
        ]
        data = [x for x in data if len(x)]
        if not data:
            continue
        counts = np.array([len(x) for x in data])
        z = np.stack([abs(x).sum(0) for x in data])
        mean = np.concatenate(data).mean(0)
        mae = z.sum(0) / counts.sum()
        if not first and counts.sum() != (117 if modal else 711):
            raise ValueError("Different set")
        meta = {
            "n": len(rows),
            "subset": "modal" if modal else "other",
            "designs": len(data),
            "seams": int(counts.sum()),
        }
        for m, bias, err in zip(MODES, mean, mae, strict=True):
            table.append(
                {
                    **meta,
                    "method": m,
                    "donor_bias_um": round(1000 * bias[0]),
                    "receiver_bias_um": round(1000 * bias[1]),
                    "donor_mae_um": round(1000 * err[0]),
                    "receiver_mae_um": round(1000 * err[1]),
                }
            )
        draws = (
            np.random.default_rng(1212)
            .multinomial(len(data), np.ones(len(data)) / len(data), 10000)
            .astype(float)
        )
        values = (draws @ z.reshape(len(data), -1)).reshape(-1, len(MODES), 2) / (
            draws @ counts
        )[:, None, None]
        for m, c in (*TESTS, ("median", "raw"), ("regret", "raw")):
            i, j = MODES.index(m), MODES.index(c)
            lo, hi = np.percentile(values[:, i] - values[:, j], [2.5, 97.5], axis=0)
            for k, name in enumerate(("donor", "receiver")):
                pairs.append(
                    {
                        **meta,
                        "method": m,
                        "control": c,
                        "metric": name,
                        "delta_um": round(1000 * (mae[i, k] - mae[j, k])),
                        "lo": round(1000 * lo[k]),
                        "hi": round(1000 * hi[k]),
                    }
                )
    return {"summary.csv": table, "pairs.csv": pairs}


def run(paired, refs, base, baseline, law, pred, grade, out, first):
    part = "first" if first else "all"
    _, bf = prior(base)
    gm, gf = inputs(baseline, "all", "grade_receiver")
    lm, lf = inputs(law, part, "predict_inverse_gather")
    pm, pf = inputs(pred, part, "predict_gather_regret")
    cm, cf = inputs(grade, part, "grade_gather_regret")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or gm["refs"] != digest(refs)
        or lm["paired"] != digest(paired / "paired.json")
        or pm["law"] != digest(law / "protocol.json")
        or cm["pred"] != digest(pred / "protocol.json")
    ):
        raise ValueError("Wrong archive")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                ("grade_gather_regret", "free_boundary_lengths", "score_stitch_program")
            ),
            "grade": digest(grade / "protocol.json"),
            "baseline": digest(baseline / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "input": digest(grade / part / "done.json")},
    )
    files = {}
    rows = []
    n = 8 if first else 500
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        path = out / f"case_{i:03d}.json"
        key = path.name
        d, o, l, p, c = [
            checked(root, seal, i)
            for root, seal in (
                (base, bf),
                (baseline, gf),
                (law, lf),
                (pred, pf),
                (grade, cf),
            )
        ]
        if (
            not l["base"] == p["base"] == o["input"] == bf[key]
            or p["input"] != lf[key]
            or c["input"] != pf[key]
        ):
            raise ValueError("Unpaired")
        row = {
            "rank": i,
            "source": stamp,
            "input": cf[key],
            "items": case(ref, d, o, l, p, c),
        }
        record_json(path, row)
        files[key] = digest(path)
        rows.append(row)
    if len(rows) != n:
        raise ValueError("Missing row")
    finish(out, part, files, summarize(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "baseline", "law", "pred", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
