"""Measure independent initial correspondence before any post-closure projection."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_conditional_links import STRATA
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from score_stitch_vertex import grade
from seam_fragments import signature
from train_relative_outlines import MODES

ARMS = ("free", *MODES)
FIELDS = (
    "valid",
    "matched",
    "over",
    "complete",
    "cut_fail",
    "complete_safe",
    "iou_ppm",
    "f1_ppm",
)


def tables(rows):
    scores = []
    pairs = []
    for tag, n in STRATA.items():
        g = [r["results"] for r in rows if tag in r["tags"]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Incorrect cohort")
        if not g:
            continue
        n = len(g)
        for k in ARMS:
            counts = {f: sum(v[k][f] for v in g) for f in FIELDS}
            for f in ("iou_ppm", "f1_ppm"):
                counts[f] = round(counts[f] / n)
            scores.append(dict(support=tag, method=k, n=n, **counts))
        w = np.random.default_rng(1212).multinomial(n, np.full(n, 1 / n), size=10000)
        for a, b in (
            ("relative", "individual"),
            ("relative", "free"),
            ("individual", "free"),
        ):
            delta = np.array(
                [[r[a][f] - r[b][f] for f in FIELDS] for r in g], dtype=float
            )
            val = delta * np.array(
                [1 if f.endswith("_ppm") else 1000000 for f in FIELDS]
            )
            ci = np.quantile(w @ val / n, [0.025, 0.975], axis=0)
            for f, x, d, lim in zip(FIELDS, delta.T, val.T, ci.T, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "method": a,
                        "control": b,
                        "metric": f,
                        "n": n,
                        "higher": int(sum(x > 0)),
                        "lower": int(sum(x < 0)),
                        "same": int(sum(x == 0)),
                        "delta_ppm": round(d.mean()),
                        "lo_ppm": round(lim[0]),
                        "hi_ppm": round(lim[1]),
                    }
                )
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, root, first):
    private(root)
    folder = root / "draw_outlines"
    m, mf = inputs(folder, "all", "draw_relative_outlines")
    _b, bf = inputs(root / "draw", "all", "draw_conditional_links")
    g, gf = inputs(root / "garments", "all", "verify_conditional_links")
    if not (
        m["paired"] == g["paired"] == digest(paired / "paired.json")
        and g["refs"] == digest(refs)
        and m["baseline"] == digest(root / "draw/all/done.json")
        and m["plan"] == digest(Path("docs/relative-outlines.md"))
    ):
        raise ValueError("Changed cohort")
    out = root / "grade_outlines"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **m["helpers"],
                **g["helpers"],
                **signature(
                    (
                        "draw_relative_outlines",
                        "verify_conditional_links",
                        "score_stitch_vertex",
                        "score_stitch_program",
                        "score_coupled_images",
                    )
                ),
            },
            "modules": g["modules"],
            "draw": digest(folder / "all/done.json"),
            "base": digest(root / "garments/all/done.json"),
            "paired": m["paired"],
            "refs": g["refs"],
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "grade_relative_outlines")[1]
    truth = cohort(paired, refs)
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        d = checked(folder, mf, i)
        prev = checked(root / "draw", bf, i)
        base = checked(root / "garments", gf, i)
        if not d["input"] == base["input"][0] == bf[name]:
            raise ValueError("Wrong image")
        target = reference(truth[i - 1])
        owner = prev["owners"]["joint"]
        frozen = prev["drawings"][owner]["entries"]["separate"]
        scores = {}
        proof = {}
        for k in ARMS:
            drawing = (
                frozen["drawing"]
                if k == "free"
                else d["outputs"][k]["closed"]["drawing"]
            )
            if (
                drawing["status"] == "ok"
                and drawing["geometry"]["stitches"]
                != frozen["drawing"]["geometry"]["stitches"]
            ):
                raise ValueError("Seam identity changed")
            z, tr, _ = grade(drawing, *target, None)
            tr = json.loads(json.dumps(tr, allow_nan=False))
            if k == "free" and (
                tr != base["proof"][owner]["initial"]
                or any(
                    z[f] != base["scores"]["joint"][f]
                    for f in ("matched", "complete", "valid")
                )
            ):
                raise ValueError("Initial matching changed")
            z["complete_safe"] = z["complete"] * (1 - z["cut_fail"])
            scores[k] = {f: z[f] for f in FIELDS}
            proof[k] = tr
        row = {
            "source": h,
            "rank": i,
            "input": [mf[name], bf[name], gf[name]],
            "tags": base["tags"],
            "results": scores,
            "proof": proof,
        }
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 25 == 0:
            print("score", i, flush=True)
    finish(out, "first" if first else "all", saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
