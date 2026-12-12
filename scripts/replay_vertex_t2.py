"""Replay native and transferred T2 on the same unsolved and solved vertex drawings."""

import argparse
from pathlib import Path

import numpy as np
from direct_vertex_control import ARMS, signatures
from draw_port_stream import archive, checked
from free_boundary_lengths import restore
from grade_port_stream import score_archive
from grade_stitch_vertex import sealed
from metric_policy_factorial import restrict
from predict_stitch_program import digest, read, record_json
from replay_t2_sources import decompose, verify
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output, reference
from score_stitch_vertex import compare
from seam_fragments import signature
from solve_shared_lengths import groups
from solve_stitch_vertex import RULES
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact, expand

METHODS = ("paired", *ARMS)
POLICIES = ("raw", "unsolved", *RULES)
OUTCOMES = ("native", "independent", "strict", "verified", "iou_ppm", "f1_ppm")
FIELDS = (
    "valid",
    "transferred",
    "native_only",
    "transfer_only",
    "gate_loss",
    "partial",
    "missing_reference",
    "extra_stitch",
    "cut_failure",
    "directed_loss",
    "rematch_loss",
    *OUTCOMES,
)
# Same-head projection, matched geometry controls, then complete systems.
CONTRASTS = [
    (m, "program", m, k) for m in METHODS for k in ("unsolved", "equal", "measured")
] + [
    ("direct", "raw", "paired", "raw"),
    ("direct", "raw", "measured_direct", "raw"),
    ("direct", "program", "paired", "raw"),
    ("direct", "program", "paired", "program"),
    ("direct", "program", "measured_direct", "measured"),
    ("direct", "program", "measured_direct", "program"),
]


def measure(native, transferred, matched, pred, gt, cut, over, stable, iou, f1):
    directed = int(matched == pred == gt > 0 and not over and not cut)
    if stable > directed:
        raise ValueError("Invalid stable flag")
    d = decompose(native, transferred, matched, pred, gt, cut, stable)
    d["directed_loss"] = d["strict"] * int(not cut and over > 0)
    d["rematch_loss"] = d["strict"] * (directed - stable)
    if d["directed_loss"] + d["rematch_loss"] != d["unstable_or_directed"]:
        raise ValueError("Loss partition")
    d.update(iou_ppm=iou, f1_ppm=f1)
    return {k: d[k] for k in FIELDS}


def replay(d, sol, trace, raw, graded, rules, gt):
    if d["status"] != "ok":
        if raw["valid"] or any(graded[k]["valid"] for k in RULES):
            raise ValueError("Missing drawing")
        return {k: dict.fromkeys(FIELDS, 0) for k in POLICIES}
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    ops = trace["ops"]
    matched = len(ops)
    pred = len(p.stitches)
    if (
        not raw["valid"]
        or matched != raw["matched"]
        or sorted(compare(p, ops)) != trace["bad"]
        or raw["complete"] != int(matched == pred == gt > 0)
    ):
        raise ValueError("Reference mismatch")
    cache = {}
    out = {}
    for k in POLICIES:
        before = k in ("raw", "unsolved")
        r = raw if before else graded[k]
        if not r["valid"]:
            if sol[k]["status"] == "ok":
                raise ValueError("Lost output")
            out[k] = dict.fromkeys(FIELDS, 0)
            continue
        step = None if before else sol[k]["step"]
        q = p if before else restore(p, **step)

        def inspect(labels, step=step, q=q):
            key = compact([step, labels])
            if key not in cache:
                cache[key] = verify(q, labels)
            return cache[key]

        native_ops = (
            []
            if k in ("raw", "equal")
            else expand(
                d["geometry"], restrict(rules["program" if k == "unsolved" else k])
            )
        )
        native, _, cut, _ = inspect(native_ops)
        transferred, _, cut2, _ = inspect(ops)
        if (
            cut != cut2
            or cut != r["cut_fail" if before else "t1_fail"]
            or len(compare(q, ops)) != r["over"]
        ):
            raise ValueError("Changed geometry")
        stable = (
            int(raw["complete"] and not cut and not r["over"])
            if before
            else r["stable_cut"]
        )
        v = measure(
            native,
            transferred,
            matched,
            pred,
            gt,
            cut,
            r["over"],
            stable,
            r["iou_ppm"],
            r["f1_ppm"],
        )
        if not before and (v["independent"], v["strict"], v["verified"]) != (
            r["t2"],
            r["strict"],
            r["verified"],
        ):
            raise ValueError("Independent replay differs")
        out[k] = v
    if any(
        out["raw"][k] != out["unsolved"][k]
        for k in FIELDS
        if k not in ("native", "native_only", "transfer_only")
    ):
        raise ValueError("Declaration changed geometry")
    return out


def summarize(rows):
    table, tests = [], []
    for tag, g in groups(rows):
        for m in METHODS:
            for k in POLICIES:
                v = {a: sum(r[m][k][a] for r in g) for a in FIELDS}
                for a in ("iou_ppm", "f1_ppm"):
                    v[a] = round(v[a] / len(g))
                table.append({"support": tag, "n": len(g), "method": m, "rule": k, **v})
        for m, k, b, h in CONTRASTS:
            delta = np.array(
                [
                    [
                        (r[m][k][a] - r[b][h][a]) / (1e6 if a.endswith("_ppm") else 1)
                        for a in OUTCOMES
                    ]
                    for r in g
                ]
            )
            for a, z, ci in zip(OUTCOMES, delta.T, interval(delta), strict=True):
                tests.append({"rule": k, "base_rule": h, **effect(tag, m, b, a, z, ci)})
    return table, tests


def run(paired, refs, old, raw, solve, prior, pred, grade, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    n = 8 if first else 500
    part = "first" if first else "all"
    original, of = archive(old, "predict_stitch_vertex")
    base, rf = score_archive(raw, "score_stitch_vertex")
    solution, sf = archive(solve, "solve_stitch_vertex")
    previous, bf = score_archive(prior, "grade_stitch_vertex")
    gen = read(pred / "protocol.json")
    score = read(grade / "protocol.json")
    pf = sealed(pred, part)
    gf = sealed(grade, part)
    if (
        len(pf) != n
        or len(gf) != n + 2
        or set(pf) != {f"case_{i:03d}.json" for i in range(1, n + 1)}
        or not set(pf) <= set(gf)
        or gen["code"] != digest(Path(__file__).with_name("direct_vertex_control.py"))
        or gen["sources"] != signatures()
        or score["code"] != digest(Path(__file__).with_name("grade_direct_control.py"))
        or score["helpers"] != signature(score["helpers"])
        or score["input"] != digest(pred / "protocol.json")
        or score["raw"] != digest(raw / "all/done.json")
        or gen["paired"] != digest(paired / "paired.json")
        or original["small"]
        or previous["raw"] != digest(raw / "protocol.json")
        or not previous["full"]
        or previous["solve"] != digest(solve / "protocol.json")
        or base["input"] != digest(old / "protocol.json")
        or solution["input"] != base["input"]
        or base["refs"] != digest(refs)
        or any(digest(Path("sewable/eval") / k) != v for k, v in base["checks"].items())
    ):
        raise ValueError("Changed source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_port_stream",
                    "replay_t2_sources",
                    "free_boundary_lengths",
                    "score_stitch_program",
                    "score_stitch_vertex",
                    "solve_shared_lengths",
                    "score_coupled_images",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
            "baseline": digest(prior / "all/done.json"),
            "score": digest(grade / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    result = {}
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        name = f"case_{i:03d}.json"
        a = checked(old, of, i)
        b = checked(raw, rf, i)
        s = checked(solve, sf, i)
        c = checked(prior, bf, i)
        d = checked(pred, pf, i)
        g = checked(grade, gf, i)
        if not (
            b["prediction"] == s["prediction"] == of[name]
            and g["input"] == pf[name]
            and c["raw"] == rf[name]
            and c["solved"] == sf[name]
            and b["unseen"] == g["unseen"] == c["unseen"]
        ):
            raise ValueError("Wrong case")
        path = out / name
        if not path.exists():
            gt = len(reference(ref)[0].stitches)
            row = {"rank": i, "source": stamp, "unseen": g["unseen"], "input": gf[name]}
            row["paired"] = replay(
                a["paired"],
                s["paths"]["paired"],
                b["trace"]["paired"],
                b["paired"],
                c["paired"],
                a["rules"],
                gt,
            )
            for m in ARMS:
                row[m] = replay(
                    d[m]["drawing"],
                    d[m]["solutions"],
                    g["proof"][m]["initial"],
                    g[m]["raw"],
                    g[m],
                    a["rules"],
                    gt,
                )
            record_json(path, row)
        r = read(path)
        if (
            r["rank"] != i
            or r["source"] != stamp
            or r["input"] != gf[name]
            or r["unseen"] != g["unseen"]
        ):
            raise ValueError("Stale row")
        rows.append(r)
        result[name] = digest(path)
        if i % 25 == 0:
            print(i, flush=True)
    folder = out / part
    folder.mkdir(exist_ok=True)
    for key, table in zip(
        ("summary.csv", "contrasts.csv"), summarize(rows), strict=True
    ):
        write(folder / key, table)
        result[part + "/" + key] = digest(folder / key)
    record_json(folder / "done.json", {"source": stamp, "files": result})
    print("complete", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "old", "raw", "solve", "prior", "pred", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
