"""Locate intrinsic errors under the same signed correspondence after panel rigid fitting."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from scipy.spatial.distance import cdist

from experiments.structure import sewn_run_slide as edit

scale = edit.scale
src = edit.src
old = edit.old
STUDY = "intrinsic_seam_spacing"
SPEC = Path("docs/intrinsic-seam-spacing.md")
MODES = ("centroid", "translation", "rigid")
CHECKS = ("edge", "same", "different", "mid_same", "mid_different", "panel_rms")


def fit(x, y):
    a = x - x.mean(0)
    b = y - y.mean(0)
    m = a.T @ b
    dot = m.trace()
    cross = m[0, 1] - m[1, 0]
    r = np.hypot(dot, cross)
    rot = np.array([[dot, cross], [-cross, dot]]) / r if r else np.eye(2)
    u, _, vt = np.linalg.svd(m)
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    other = u @ vt
    error = a @ rot - b
    if not np.isclose(np.linalg.det(rot), 1.0) or not np.isclose(
        np.sum(error**2), np.sum((a @ other - b) ** 2), atol=1e-7, rtol=1e-10
    ):
        raise ValueError("Rigid fit mismatch")
    return [x - y, a - b, error]


def spacing(x, y, runs):
    if x.shape != y.shape or x.shape != (2 * len(runs), 2):
        raise ValueError("Two endpoints per edge required")
    d = np.abs(cdist(x, x) - cdist(y, y))
    mx, my = (v.reshape(-1, 2, 2).mean(1) for v in (x, y))
    mid = np.abs(cdist(mx, mx) - cdist(my, my))
    i = np.arange(len(runs))
    diff = i[:, None] != i
    same = np.equal.outer(runs, runs)

    def largest(mask):
        return float(
            d[np.repeat(np.repeat(mask, 2, axis=0), 2, axis=1)].max(initial=0.0)
        )

    return {
        "edge": largest(~diff),
        "same": largest(same & diff),
        "different": largest(~same),
        "mid_same": float(mid[same & diff].max(initial=0.0)),
        "mid_different": float(mid[~same].max(initial=0.0)),
    }


def case(raw, row, prior, ref):
    entry = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"]
    obj = entry["drawing"]["geometry"]
    p = old.restore(
        old.parse_output(old.compact(obj), "geometry")[0], **entry["solution"]["step"]
    )
    target = old.reference(ref)[0]
    m = {tuple(k): tuple(v) for k, v in row["exit"]}
    if not row["stable"] or not src.graph.signed(
        src.graph.system(p), src.graph.system(target), row["panels"], m
    ):
        raise ValueError("Map drift")
    x, y = map(scale.shapes, (p, target))
    sq = np.zeros(3)
    peak = np.zeros(3)
    sizes = dict.fromkeys(CHECKS, 0.0)
    count = 0
    for name, panel in p.panels.items():
        nodes = [u for u in m if u[0] == name]
        if not nodes:
            continue
        grouped = edit.runs(src.graph.cycle(panel), {u[1] for u in nodes})
        group = {i: j for j, (run, _, _) in enumerate(grouped) for i in run}
        a = scale.points(x, nodes).reshape(-1, 2)
        b = scale.points(y, [m[u] for u in nodes]).reshape(-1, 2)
        count += len(a)
        errors = np.linalg.norm(fit(a, b), axis=2)
        sq += np.sum(errors**2, axis=1)
        peak = np.maximum(peak, errors.max(axis=1))
        d = spacing(a, b, [group[u[1]] for u in nodes])
        d["panel_rms"] = float(np.sqrt(np.mean(errors[-1] ** 2)))
        for k, v in d.items():
            sizes[k] = max(sizes[k], v)
    if (
        np.any(np.diff(sq) > 1e-5)
        or abs(np.sqrt(sq[0] / count) - prior["result"]["final"]["rms"]) > 1e-6
    ):
        raise ValueError("Changed RMS")
    blocked = {
        k: int(v > (20 if k == "panel_rms" else 40) + 1e-7) for k, v in sizes.items()
    }
    if any(blocked.values()) and min(peak) <= 20:
        raise ValueError("Contradicted necessary condition")
    blocked["between_only"] = int(
        not blocked["edge"] and (blocked["same"] or blocked["different"])
    )
    blocked["blocked"] = max(blocked.values())
    blocked["unresolved"] = int(not blocked["blocked"] and min(peak) > 20)
    return {
        "n": count,
        "squared": sq.tolist(),
        "peak": peak.tolist(),
        "distances": sizes,
        "flags": blocked,
    }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    counts = []
    fits = []
    for k, n in (
        ("matched", 301),
        ("success", 109),
        ("original", 87),
        ("merged_only", 10),
        ("extra", 12),
        ("unseen", 29),
        ("novel", 4),
    ):
        seq = [r["result"] for r in rows if r["groups"][k]]
        if len(seq) != n:
            raise ValueError("Wrong group")
        counts.append(
            {
                "group": k,
                "n": n,
                **{v: sum(r["flags"][v] for r in seq) for v in seq[0]["flags"]},
            }
        )
        sq = np.array([r["squared"] for r in seq])
        obs = np.array([r["n"] for r in seq])
        for j, mode in enumerate(MODES):
            improvement = sq[:, 0] - sq[:, j]
            removal = np.divide(
                improvement, sq[:, 0], out=np.zeros(n), where=sq[:, 0] > 0
            )
            fits.append(
                {
                    "group": k,
                    "mode": mode,
                    "n": n,
                    "rms_um": round(1000 * np.median(np.sqrt(sq[:, j] / obs))),
                    "median_removed_ppm": round(1e6 * np.median(removal)),
                    "pooled_removed_ppm": round(
                        1e6 * improvement.sum() / sq[:, 0].sum()
                    ),
                    "within20": sum(r["peak"][j] <= 20 for r in seq),
                }
            )
    rigid = all(
        r["median_removed_ppm"] >= 500000
        for r in fits
        if r["group"] in ("original", "extra") and r["mode"] == "rigid"
    )
    intrinsic = all(
        2 * r["blocked"] >= r["n"]
        for r in counts
        if r["group"] in ("original", "extra")
    )
    cross = next(r["between_only"] for r in counts if r["group"] == "success")
    return {
        "intrinsic_spacing.csv": counts,
        "rigid_alignment.csv": fits,
        "spacing_decision.csv": [
            {
                "coordinate": int(rigid),
                "intrinsic": int(intrinsic),
                "between_only": cross,
                "consider_spacing": int(not rigid and intrinsic and cross >= 10),
            }
        ],
    }


def run(root, paired, refs, published):
    old.private(root)
    paths = {
        "draw": src.ARCHIVES["draw"],
        src.STUDY: scale.SOURCE,
        scale.STUDY: edit.SOURCE,
    }
    archives = [
        (root / k, old.old.src.orig.bind(root / k, h)) for k, h in paths.items()
    ]
    if (
        digest(paired / "geometry.val.jsonl") != old.old.src.IMAGES
        or digest(refs) != read(root / src.STUDY / "protocol.json")["refs"]
    ):
        raise ValueError("Wrong split")
    targets = old.cohort(paired, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paths": paths,
        "refs": digest(refs),
        "helpers": [
            digest(Path(m.__file__))
            for m in (src, src.graph, scale, old, scale.metrics, edit)
        ],
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            row, prior = [old.checked(d, f, i) for d, f in archives[1:]]
            deps = [f[key] for _, f in archives]
            if deps[:2] != prior["input"][::2]:
                raise ValueError("Unpaired")
            result = (
                case(old.checked(*archives[0], i), row, prior, targets[i - 1])
                if row["oriented"]
                else None
            )
            rows.append(
                {
                    "rank": i,
                    "input": deps,
                    "groups": {**prior["groups"], "success": row.get("joint", 0)},
                    "result": result,
                }
            )
            if i % 100 == 0:
                print(i, flush=True)
        edit.exact.prev.p.writer.save(
            out, part, rows, published, tables(rows) if n == 500 else None
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
