"""Factor generated gather arc error while keeping each witness fixed."""

import argparse
from pathlib import Path

import numpy as np
from audit_gather_retrieval import PREV, ranks
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_gather_vectors import load
from grade_gather_vectors import BANK, CROSS, PRED, SEAL, assignment, fits
from paired_program_peers import DEVELOPMENT, archive
from predict_gather_vectors import common, index, length_log
from predict_stitch_program import digest
from project_stitch_addresses import answers
from seam_fragments import signature

HISTORY = "697963c83bf42a05e0242d9975d44df19f8dbd7f099acb5ad3e1e77ddf9f9f19"
PLAN = Path("docs/gather-arc-factors.md")
LEVELS = (0, 25, 50, 75, 90, 100)
ARMS = ("generated", "size", "ratio", "both")


def mix(x, y, size, ratio):
    if (
        x.shape != y.shape
        or not np.isfinite(x + y).all()
        or (x < 0).any()
        or (y < 0).any()
    ):
        raise ValueError("Bad lengths")
    out = x.copy().astype(float)
    ok = (np.minimum(x, y) > 0).all(1)
    delta = np.log(y[ok] / x[ok])
    mean = delta.mean(1, keepdims=True)
    out[ok] *= np.exp(size * mean + ratio * (delta - mean))
    return out


def direct(q, req):
    t = np.divide(q[:, 0], q[:, 1], out=np.full(len(q), 1.1), where=q[:, 1] > 0).clip(
        1.1
    )
    return int(all(fits(x, v) for items, v in zip(req, t, strict=True) for x in items))


def evaluate(groups, ops, maps, table, old, hist):
    x = np.array([[r["d"], r["r"]] for r in groups], float).reshape(-1, 2)
    if hist:
        ids = common(groups, table)
        if len(ids) != hist["n"]:
            raise ValueError("Changed neighbors")
        samples = np.array([[table[tuple(g["key"])][j] for g in groups] for j in ids])
    decisions = []
    for a in maps:
        if any(z["kind"] == "ease" and not z["original"] for z in a):
            continue
        req = assignment(groups, ops, a)
        y = np.array(
            [[sum(z[k] for z in items) for k in ("x", "y")] for items in req], float
        ).reshape(-1, 2)
        invalid = int((np.minimum(x, y) <= 0).any(1).sum())
        result = {
            "original": int(all(z["original"] for z in a)),
            "zero": invalid,
            "direct": [direct(mix(x, y, 0, l / 100), req) for l in LEVELS],
        }
        if hist:
            good = np.array(
                [
                    all(
                        fits(z, t)
                        for t, items in zip(row, req, strict=True)
                        for z in items
                    )
                    for row in samples[:, :, 0]
                ]
            )
            arc = (x, mix(x, y, 1, 0), mix(x, y, 0, 1), y)
            scores = np.stack(
                [length_log(samples[:, :, 1:], m).mean(1) for m in arc], axis=1
            )
            result["rank"] = ranks(scores, good).tolist()
        decisions.append(result)
    if bool(decisions) != old["eligible"] or bool(hist) != (
        old["eligible"] and not old["scores"]["contour"]["sewn"]
    ):
        raise ValueError("Eligibility change")
    if hist:
        g = [v["rank"] for v in decisions]
        if (
            min(r[0] for r in g),
            min(r[-1] for r in g),
            max(r[-1] for r in g),
        ) != tuple(
            hist["rank"][k] for k in ("length", "reference_best", "reference_worst")
        ):
            raise ValueError("Rank replay failed")
    return {
        "maps": decisions,
        "failed": bool(hist),
        "nonmodal": old["nonmodal"],
        "baseline": old["scores"]["contour"]["sewn"],
    }


def effect(delta, resample):
    lo, hi = np.percentile(resample @ delta, [2.5, 97.5])
    return {
        "gain": int(sum(delta > 0)),
        "loss": int(sum(delta < 0)),
        "delta": int(delta.sum()),
        "lo": round(float(lo), 4),
        "hi": round(float(hi), 4),
    }


def tables(rows):
    rng = np.random.default_rng(1212)
    failures = [r for r in rows if r["failed"]]
    if len(failures) != 45 or sum(bool(r["maps"]) for r in rows) != 132:
        raise ValueError("Denominator")
    resample = rng.multinomial(45, np.full(45, 1 / 45), size=10000)
    ranksum = []
    pairs = []
    recovery = []
    for label, fn in (("all", max), ("any", min)):
        pos = np.array(
            [[fn(v["rank"][j] for v in r["maps"]) for j in range(4)] for r in failures]
        )
        for j, m in enumerate(ARMS):
            ranksum.append(
                {
                    "witness": label,
                    "method": m,
                    "n": 45,
                    **{"top" + str(k): int(sum(pos[:, j] <= k)) for k in (1, 5, 10)},
                }
            )
        for j, k in ((1, 0), (2, 0), (3, 0), (2, 1), (3, 2), (3, 1)):
            for n in (1, 5, 10):
                d = (pos[:, j] <= n).astype(int) - (pos[:, k] <= n)
                pairs.append(
                    {
                        "witness": label,
                        "arm": ARMS[j],
                        "base": ARMS[k],
                        "cut": n,
                        **effect(d, resample),
                    }
                )
    for cohort, n in (("full", 500), ("nonmodal", 303), ("failed", 45)):
        g = [r for r in rows if cohort == "full" or r[cohort]]
        if len(g) != n:
            raise ValueError("Changed cohort")
        w = rng.multinomial(n, np.full(n, 1 / n), size=10000)

        for label, fn in (("all", min), ("any", max)):
            old = np.array(
                [fn((v["original"] for v in r["maps"]), default=0) for r in g]
            )
            if label == "any" and old.tolist() != [r["baseline"] for r in g]:
                raise ValueError("Replay drift")
            hits = np.array(
                [
                    [
                        fn((v["direct"][j] for v in r["maps"]), default=0)
                        for j in range(len(LEVELS))
                    ]
                    for r in g
                ]
            )
            for j, level in enumerate(LEVELS):
                recovery.append(
                    {
                        "subset": cohort,
                        "witness": label,
                        "percent": level,
                        "n": n,
                        "zero": sum(any(v["zero"] for v in r["maps"]) for r in g),
                        "passed": int(hits[:, j].sum()),
                        "baseline": int(old.sum()),
                        **effect(hits[:, j] - old, w),
                        "vs_raw": int((hits[:, j] - hits[:, 0]).sum()),
                    }
                )
    return {
        "arcfactor_rank.csv": ranksum,
        "arcfactor_delta.csv": pairs,
        "arcfactor_direct.csv": recovery,
    }


def run(data, val, root, first, published):
    paths = [
        ("vector_predictions", "predict_gather_vectors", PRED),
        ("vector_scores", "grade_gather_vectors", PREV),
        ("gather_witnesses", "enumerate_gather_witnesses", SEAL),
        ("cycle_amounts", "predict_cycle_amounts", CROSS),
        ("vector_rank", "audit_gather_retrieval", HISTORY),
    ]
    sources = []
    for folder, script, seal in paths:
        path = root / folder
        if digest(path / "all/done.json") != seal:
            raise ValueError("Changed archive")
        sources.append((path, inputs(path, "all", script)[1]))
    cases, _, seal = answers(val.parent / "paired", val, False)
    if seal != DEVELOPMENT or digest(root / "vector_fit/all/done.json") != BANK:
        raise ValueError("Changed data")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "bank": BANK,
        "val": seal,
        "helpers": signature(
            (
                "predict_gather_vectors",
                "grade_gather_vectors",
                "paired_program_peers",
                "audit_gather_retrieval",
                "project_stitch_addresses",
                "draw_port_stream",
                "fit_gather_vectors",
            )
        ),
    }
    stamp["sources"] = [list(p) for p in paths]
    out = root / "arc_factors"

    def sig(name):
        return [s[name] for _, s in sources]

    if published:
        record, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if record != stamp or any(
            r["input"] != sig(f"case_{i:03d}.json") for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Wrong archive")
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced arc factor results")
        return
    table = index(load(data, root), cases)

    def one(i, name):
        old = checked(*sources[1], i)
        hashes = sig(name)
        p = checked(*sources[0], i)
        w = checked(*sources[2], i)
        c = checked(*sources[3], i)
        h = checked(*sources[4], i)
        if p["design"] != cases[i - 1]["design_id"] or h["input"] != hashes[:4]:
            raise ValueError("Wrong order")
        result = evaluate(
            p["plan"]["groups"] if p["plan"] else [],
            c["geometry"]["shape"]["contour"] if c["geometry"] else [],
            w["maps"].get("shape", []),
            table,
            old,
            h["audit"],
        )
        return {"input": hashes, **result}

    rows = archive(out, stamp, first, one, tables)
    folder = out / ("first" if first else "all")
    for k in sorted(folder.glob("*.csv")):
        print(k.name, digest(k))
    print(sum(bool(r["maps"]) for r in rows), digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "val", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
