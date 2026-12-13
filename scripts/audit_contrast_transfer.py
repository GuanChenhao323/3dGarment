"""Trace predicted amounts to solved seams on the original correspondence."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_stitch_vertex import sealed
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from probe_gather_contrast import ARMS, paired_counts
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups

from sewable.gen.stitch_program import compact, expand


def observe(p, q, truth, ops):
    lookup = {pair(*op[1:3]): op for op in ops}
    result = []
    for i, t in enumerate(truth):
        if t[0] != "gather" or round(t[3], 5) == 1.1:
            continue
        pred = lookup[pair(*t[1:3])]
        if pred[0] != "gather" or tuple(pred[1]) != tuple(t[1]):
            continue
        err = p.edge(tuple(t[1])).length() * abs(1 / t[3] - 1 / pred[3])
        result.append(
            [
                i,
                int(err <= 3),
                round(err * 1000),
                int(q is not None and residual(q, t) <= 3),
                int(residual(p, t) <= 3),
            ]
        )
    return result


def trace(base, old, src, row):
    entry = base["independent"]
    data = {}
    obj = entry["drawing"].get("geometry")
    if entry["drawing"]["status"] != "ok":
        if any(row["local"][m]["eligible"] for m in ARMS):
            raise ValueError("Credited rejection")
        return {m: [] for m in ARMS}
    p = parse_output(compact(obj), "geometry")[0]
    truth = old["proof"]["independent"]["initial"]["ops"]
    for m in ARMS:
        ev = (entry if m == "independent" else src)["solutions"][m]
        rules = (base if m == "independent" else src)["rules"][m]
        q = restore(p, **ev["step"]) if ev["status"] == "ok" else None
        stat = row["stats"][m]
        if bool(stat["valid"]) != (q is not None) or (
            q is not None and sum(residual(q, t) > 3 for t in truth) != stat["over"]
        ):
            raise ValueError("Different projection")
        data[m] = observe(p, q, truth, expand(obj, rules))
        diag = row["local"][m]
        if [len(data[m]), sum(x[1] for x in data[m]), sum(x[2] for x in data[m])] != [
            diag[k] for k in ("eligible", "within", "error_um")
        ]:
            raise ValueError("Different requests")
    return data


def summarize(rows):
    summary = []
    tests = []
    for support, g in groups(rows):
        units = []
        pool = {m: [] for m in ARMS}
        for row in g:
            obs = row["obs"]
            if any(
                [(x[0], x[4]) for x in obs[m]] != [(x[0], x[4]) for x in obs[ARMS[0]]]
                for m in ARMS
            ):
                raise ValueError("Changed seam")
            if not obs[ARMS[0]]:
                continue
            unit = []
            for m in ARMS:
                pool[m].extend(obs[m])
                unit.append(
                    [
                        len(obs[m]),
                        sum(x[1] for x in obs[m]),
                        sum(x[2] for x in obs[m]) / 1000,
                        sum(x[3] for x in obs[m]),
                    ]
                )
            units.append(unit)
        if not units:
            continue
        totals, paired = paired_counts(units)
        meta = {
            "support": support,
            "n": len(g),
            "designs": len(units),
            "eligible": len(pool[ARMS[0]]),
        }
        for m, (_, hits, error, post) in zip(ARMS, totals, strict=True):
            items = pool[m]
            summary.append(
                dict(
                    **meta,
                    method=m,
                    requested=int(hits),
                    mae_um=round(1000 * error / len(items)),
                    raw=sum(x[4] for x in items),
                    solved=int(post),
                    both=sum(x[1] * x[3] for x in items),
                    fixed=sum((1 - x[4]) * x[3] for x in items),
                    lost=sum(x[4] * (1 - x[3]) for x in items),
                )
            )
        for effect in paired:
            m, b = effect["method"], effect["control"]
            key = effect["metric"]
            col = {"hit_ppm": 1, "error_um": 2, "both_ppm": 3}[key]
            effect["metric"] = {"hit_ppm": "request_ppm", "both_ppm": "solved_ppm"}.get(
                key, key
            )
            sign = -1 if col == 2 else 1
            diff = [
                sign * (x[col] - y[col]) for x, y in zip(pool[m], pool[b], strict=True)
            ]
            tests.append(
                dict(
                    **meta,
                    **effect,
                    better=sum(z > 0 for z in diff),
                    worse=sum(z < 0 for z in diff),
                )
            )
    if len(rows) == 500 and summary[0]["eligible"] != 711:
        raise ValueError("Changed cohort")
    return {"summary.csv": summary, "pairs.csv": tests}


def run(base, baseline, pred, grade, out, first):
    part = "first" if first else "all"
    _, bf = prior(base)
    _, gf = inputs(baseline, "all", "grade_receiver")
    pf = sealed(pred, part)
    gm, files = inputs(grade, part, "grade_gather_contrast")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or gm["baseline"] != digest(baseline / "all/done.json")
        or gm["pred"] != digest(pred / "protocol.json")
        or read(grade / f"input_{part}.json")["input"]
        != digest(pred / part / "done.json")
    ):
        raise ValueError("Invalid source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "probe_gather_contrast",
                    "grade_gather_contrast",
                    "grade_receiver",
                    "run_free_boundary",
                )
            ),
            "grade": digest(grade / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "input": digest(grade / part / "done.json")},
    )
    rows = []
    hashes = {}
    for i in range(1, 9 if first else 501):
        path = out / f"case_{i:03d}.json"
        row = checked(grade, files, i)
        old = checked(baseline, gf, i)
        src = checked(pred, pf, i)
        if (
            not old["input"] == src["base"] == bf[path.name]
            or row["input"] != pf[path.name]
        ):
            raise ValueError("Unpaired archives")
        item = {
            "rank": i,
            "unseen": row["unseen"],
            "source": stamp,
            "input": files[path.name],
            "obs": trace(checked(base, bf, i), old, src, row),
        }
        record_json(path, item)
        hashes[path.name] = digest(path)
        rows.append(item)
    finish(out, part, hashes, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "baseline", "pred", "grade", "out"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
