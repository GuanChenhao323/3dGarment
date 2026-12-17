"""Score sealed profile estimates including inconsistent and out-of-support cases."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from check_slot_incidence import reference, signature_key
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import METHODS, seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from seam_fragments import signature
from summarize_visual_mates import interval


def metrics(pred, target, base, slots):
    if len(pred) != len(base) or any(type(v) != int or v < 0 for v in pred):
        raise ValueError("Invalid count")
    n = sum(pred)
    total = sum(i * v for i, v in enumerate(pred))
    y = np.bincount(target, minlength=len(pred))
    err = int(np.abs(y - np.pad(pred, (0, len(y) - len(pred)))).sum())
    odd = total % 2
    bad = int(not n or n > slots or total < 2)
    return {
        "l1": err,
        "hit": int(err == 0),
        "odd": odd,
        "invalid_size": bad,
        "invalid": int(bool(bad or odd)),
        "diff_panels": int(n != sum(base)),
        "diff_endpoints": int(total != sum(i * v for i, v in enumerate(base))),
    }


def tables(rows):
    scores = []
    pairs = []
    for label in ("all", "unseen", "novel", "miss"):
        g = [r["scores"] for r in rows if label == "all" or r[label]]
        if (
            len(rows) == 500
            and len(g) != {"all": 500, "unseen": 111, "novel": 42, "miss": 36}[label]
        ):
            raise ValueError("Wrong support")
        if not g:
            continue
        for k in METHODS:
            sums = {f: sum(x[k][f] for x in g) for f in g[0][k]}
            scores.append({"support": label, "method": k, "n": len(g), **sums})
            if k == "joint":
                continue
            metrics = ("l1", "hit", "invalid")
            d = np.array([[v[k][t] - v["joint"][t] for t in metrics] for v in g])
            for t, col, (mean, lo, hi) in zip(metrics, d.T, interval(d), strict=True):
                pairs.append(
                    {
                        "support": label,
                        "method": k,
                        "metric": t,
                        "higher": int(sum(col > 0)),
                        "lower": int(sum(col < 0)),
                        "same": int(sum(col == 0)),
                        "delta_ppm": mean,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return {"marginal_scores.csv": scores, "marginal_pairs.csv": pairs}


def run(root, paired, refs, first, published):
    private(root)
    src = {
        "marginal_draw": "marginal_draw",
        "full_incidence": "full_incidence",
        "cone_grade": "grade_cone",
    }
    files = {k: inputs(root / k, "all", v) for k, v in src.items()}
    (m, f), (full, g), (c, h) = files.values()
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    if (
        m["plans"] != full["sources"]["plans"]
        or m["training"] != full["training"]
        or full["sources"]["cone_grade"] != hashes["cone_grade"]
        or m["plan"] != digest(Path("docs/profile-prediction.md"))
        or c["paired"] != digest(paired / "paired.json")
        or c["refs"] != digest(refs)
    ):
        raise ValueError("Unpaired experiment")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/profile-median-checks.md")),
        "sources": hashes,
        "helpers": {
            **m["helpers"],
            **full["helpers"],
            **signature(
                (*src.values(), "score_coupled_images", "summarize_visual_mates")
            ),
        },
    }
    out = root / "marginal_grade"
    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        if old != stamp:
            raise ValueError("Changed protocol")
        rows = [checked(out, idx, i) for i in range(1, 501)]
        for name, table in tables(rows).items():
            if (
                render(table) != (out / "all" / name).read_bytes()
                or render(table) != (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Changed scores")
        print("Verified marginal results")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        r, b, z = [checked(root / k, a, i) for k, (_, a) in files.items()]
        if b["input"][0] != r["input"] or b["input"][2] != h[name]:
            raise ValueError("Different plan")
        target = signature_key(reference(truth[i - 1]["geometry_text"]))
        base = r["pred"]["joint"]
        scores = {k: metrics(r["pred"][k], target, base, m["slots"]) for k in METHODS}
        if scores["joint"]["hit"] != 1 - sum(
            b["totals"][k] for k in ("miss_panels", "miss_stitches", "miss_degrees")
        ):
            raise ValueError("Different degree comparison")
        novel = b["target"] != "seen"
        rows.append(
            {
                "rank": i,
                "input": [f[name], g[name], h[name]],
                "unseen": "unseen" in z["tags"],
                "novel": novel,
                "miss": novel and not b["totals"]["incidence"],
                "scores": scores,
            }
        )
    data = tables(rows)
    seal(out, stamp, rows, first, data)
    print(render(data["marginal_scores.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
