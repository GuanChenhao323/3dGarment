"""Use the two frozen prediction archives and the two independent geometric audits."""

import argparse
from collections import Counter
from pathlib import Path

from draw_external_fronts import FAMILIES, METHODS, SAMPLE, N
from draw_port_stream import checked
from grade_external_fronts import shift
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from seam_fragments import signature
from stitch_topology import contour_key
from summarize_visual_mates import write

SPLITS = ("all", "later", *FAMILIES)
ARMS = ("original", "foreground")
METRICS = ("iou_ppm", "balanced_ppm", "f1_ppm", "panel_error")
SIZE = N * SAMPLE


def balanced(ppm, n_pred, n_gt):
    if min(n_pred, n_gt) < 0 or not 0 <= ppm <= 1000000:
        raise ValueError("Invalid measurements")
    return round(ppm * n_gt / max(n_pred, n_gt)) if n_pred and n_gt else 0


def get(root):
    meta = read(root / "protocol.json")
    done = read(root / "all/done.json")
    if (
        done["source"] != digest(root / "protocol.json")
        or signature(meta["helpers"]) != meta["helpers"]
    ):
        raise ValueError("Different archives")
    return meta, done["files"]


def load_cases(pred, grade):
    b, h = get(pred)
    g, z = get(grade)
    if (
        g["pred"] != digest(pred / "protocol.json")
        or len(b["cases"]) != SIZE
        or len(h) != SIZE
        or g["code"] != digest(Path(__file__).with_name("grade_external_fronts.py"))
    ):
        raise ValueError("Changed predictions or grades")
    rows = []
    for i, c in enumerate(b["cases"], 1):
        r = checked(pred, h, i)
        q = checked(grade, z, i)
        if (
            q["blind"] != h[f"case_{i:03d}.json"]
            or c["family"] != q["family"]
            or not q["structure"]["reference"]
        ):
            raise ValueError("Unpaired or unscorable case")
        j = shift(i, SIZE)
        moved = grade / f"shift_{i:03d}.json"
        if (
            digest(moved) != z[moved.name]
            or read(moved)["target"] != z[f"case_{i:03d}.json"]
            or read(moved)["prediction"] != h[f"case_{j:03d}.json"]
        ):
            raise ValueError("Wrong shifted control")
        u = q["structure"]
        plans = [shape(x["actions"]) for x in r["beam"]]
        selected = plans[r["pick"]] if plans else None
        count = len(selected[0]) if selected else 0
        graph = contour_key(*selected) if selected else None
        record = {
            "image": r["image"],
            "input": q["input"],
            "family": c["family"],
            "target": u["gt_panels"],
            "count": count,
            "graph": graph,
            "scores": {},
        }
        for m in METHODS:
            v = q["scores"][m]
            n = count if v["scored"] else 0
            if v["scored"] and n != len(r["drafts"]["free"]["geometry"]["panels"]):
                raise ValueError("Wrong graph size")
            record["scores"][m] = {
                **v,
                "panel_error": abs(n - u["gt_panels"]),
                "balanced_ppm": balanced(v["iou_ppm"], n, u["gt_panels"]),
            }
        rows.append(record)
    return b, rows


def aggregate(rows):
    counts = []
    changes = []
    for group in SPLITS:
        part = [
            v
            for i, v in enumerate(rows)
            if group == "all"
            or (group == "later" and i >= N)
            or group == v[0]["family"]
        ]
        n = len(part)
        for j, arm in enumerate(ARMS):
            seq = [v[j] for v in part]
            sizes = Counter(r["count"] for r in seq)
            graphs = Counter(r["graph"] for r in seq if r["graph"] is not None)
            mode = max(sizes, key=lambda k: (sizes[k], -k))
            for m in METHODS:
                vals = [r["scores"][m] for r in seq]
                counts.append(
                    {
                        "support": group,
                        "input": arm,
                        "method": m,
                        "n": n,
                        "target_panels": sum(r["target"] for r in seq),
                        "output_panels": sum(r["count"] for r in seq),
                        "mode": mode,
                        "freq": sizes[mode],
                        "graphs": len(graphs),
                        "most": max(graphs.values(), default=0),
                        "hits": sum(r["count"] == r["target"] for r in seq),
                        "excess": sum(r["count"] > r["target"] for r in seq),
                        "links": sum(z["matched"] for z in vals),
                        **{
                            k: round(sum(z[k] for z in vals) / n)
                            if k.endswith("_ppm")
                            else sum(z[k] for z in vals)
                            for k in METRICS
                        },
                    }
                )
        for m in METHODS:
            for k in METRICS:
                diff = [b["scores"][m][k] - a["scores"][m][k] for a, b in part]
                changes.append(
                    {
                        "support": group,
                        "method": m,
                        "metric": k,
                        "n": n,
                        "higher": sum(z > 0 for z in diff),
                        "lower": sum(z < 0 for z in diff),
                        "tied": diff.count(0),
                        "total": sum(diff),
                    }
                )
    return counts, changes


def run(before, grade_before, after, grade_after, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Use a private directory")
    old, x = load_cases(before, grade_before)
    new, y = load_cases(after, grade_after)
    if (
        old.get("foreground", False)
        or not new["foreground"]
        or any(
            old[k] != new[k] for k in ("models", "cases", "paired", "checks", "helpers")
        )
        or any(
            a[k] != b[k]
            for a, b in zip(x, y, strict=True)
            for k in ("input", "image", "family", "target")
        )
        or len({a["image"] for a in x}) != SIZE
    ):
        raise ValueError("Unpaired input or weights")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": [
                digest(f / "all/done.json")
                for f in (before, grade_before, after, grade_after)
            ],
        },
    )
    table, moves = aggregate(list(zip(x, y, strict=True)))
    for name, seq in (("scores", table), ("moves", moves)):
        write(out / (name + ".csv"), seq)
    record_json(
        out / "done.json", {k: digest(out / (k + ".csv")) for k in ("scores", "moves")}
    )
    print("complete", SIZE)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("before", "grade_before", "after", "grade_after", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
