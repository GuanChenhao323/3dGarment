"""Check the paired archive links and report vertex displacement before projection."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_gather_span import ARMS
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature


def verify(root, script):
    meta, files = inputs(root, "all", script)
    _, head = inputs(root, "first", script)
    expected = {f"case_{i:03d}.json" for i in range(1, 501)}
    if {k for k in files if k.endswith(".json")} != expected or any(
        head[f"case_{i:03d}.json"] != files[f"case_{i:03d}.json"] for i in range(1, 9)
    ):
        raise ValueError("Changed sample or prefix")
    return meta, files


def distance(base, new, center=False):
    if base["status"] != "ok" or new["status"] != "ok":
        raise ValueError("Expected valid drawings")
    x = base["geometry"]
    y = new["geometry"]
    if x["stitches"] != y["stitches"]:
        raise ValueError("Changed sewing graph")
    distances = []
    for a, b in zip(x["panels"], y["panels"], strict=True):
        if {k: v for k, v in a.items() if k != "verts"} != {
            k: v for k, v in b.items() if k != "verts"
        }:
            raise ValueError("Changed geometry type")
        delta = np.asarray(a["verts"]) - np.asarray(b["verts"])
        if (center and abs(delta.mean(0)).max() > 1e-7) or not np.isfinite(delta).all():
            raise ValueError("Changed center")
        distances.append(abs(delta).sum(1).max())
    return float(max(distances))


def paired(base, new, d):
    a, b = base["independent"], new["independent"]
    return {
        "delta": d,
        "iou": b["iou_ppm"] - a["iou_ppm"],
        "f1": b["f1_ppm"] - a["f1_ppm"],
        "raw_iou": new["raw"]["iou_ppm"] - base["raw"]["iou_ppm"],
        "raw_f1": new["raw"]["f1_ppm"] - base["raw"]["f1_ppm"],
        "verified": b["verified"] - a["verified"],
        "t2": b["t2"] - a["t2"],
        "over": b["over"] - a["over"],
    }


def summary(rows):
    results = []
    for m in (*ARMS, "transfer"):
        z = [r["cases"][m] for r in rows if m in r["cases"]]
        for tag, part in (
            ("valid", z),
            ("same", [t for t in z if t["delta"] == 0]),
            ("within", [t for t in z if 0 < t["delta"] <= 10]),
            ("beyond", [t for t in z if t["delta"] > 10]),
        ):
            if not part:
                continue
            motion = [v["delta"] for v in part]
            results.append(
                {
                    "n": len(rows),
                    "method": m,
                    "subset": tag,
                    "designs": len(part),
                    "median_um": round(1000 * np.median(motion)),
                    "max_um": round(1000 * max(motion)),
                    **{
                        k + "_delta_ppm": round(float(np.mean([v[k] for v in part])))
                        for k in ("raw_iou", "raw_f1", "iou", "f1")
                    },
                    **{
                        k + "_net": sum(v[k] for v in part)
                        for k in ("t2", "verified", "over")
                    },
                }
            )
    return {"summary.csv": results}


def run(base, grade, pred, scores, audit, transport, final, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    _, bf = prior(base)
    roots = (grade, pred, scores, audit, transport, final)
    scripts = (
        "grade_receiver",
        "predict_gather_span",
        "grade_gather_span",
        "audit_gather_span",
        "transport_gather_span",
        "grade_transport_span",
    )
    checked_inputs = [
        verify(root, name) for root, name in zip(roots, scripts, strict=True)
    ]
    files = [f for _, f in checked_inputs]
    for j, k in ((2, 1), (3, 1), (4, 1), (5, 4)):
        if checked_inputs[j][0]["input"] != digest(roots[k] / "protocol.json"):
            raise ValueError("Wrong parent")
        for part in ("first", "all"):
            if read(roots[j] / ("input_" + part + ".json"))["input"] != digest(
                roots[k] / part / "done.json"
            ):
                raise ValueError("Wrong split")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "compare_vertex_transfer",
                    "draw_port_stream",
                    "predict_inverse_gather",
                    "direct_gather_mode",
                )
            ),
            "base": digest(base / "all/done.json"),
            "inputs": {
                k: digest(r / "all/done.json")
                for k, r in zip(scripts, roots, strict=True)
            },
        },
    )
    stamp = digest(out / "protocol.json")
    seals = {}
    rows = []
    for i in range(1, 501):
        f = out / f"case_{i:03d}.json"
        k = f.name
        b = checked(base, bf, i)
        old, p, s, a, t, g = [
            checked(root, v, i) for root, v in zip(roots, files, strict=True)
        ]
        if (
            not bf[k] == old["input"] == p["base"] == t["base"]
            or not files[1][k] == s["input"] == a["input"] == t["input"]
            or g["input"] != files[4][k]
            or not old["unseen"] == s["unseen"] == g["unseen"]
            or not old["checks"]["independent"]
            == s["checks"]["base"]
            == g["checks"]["base"]
        ):
            raise ValueError("Unpaired grades")
        cases = {}
        orig = b["independent"]["drawing"]
        for m in (*ARMS, "transfer"):
            drawing = t["drawing"] if m == "transfer" else p[m]["drawing"]
            new = (g if m == "transfer" else s)["checks"][m]
            if (drawing["status"] == "ok") != (orig["status"] == "ok"):
                raise ValueError("Validity differed")
            if orig["status"] != "ok":
                continue
            d = distance(orig, drawing, m == "transfer")
            if m == "transfer" and (
                round(d * 1000) != t["info"]["max_um"] or t["info"] != g["info"]
            ):
                raise ValueError("Motion mismatch")
            cases[m] = paired(s["checks"]["base"], new, d)
        row = {"rank": i, "source": stamp, "cases": cases}
        record_json(f, row)
        rows.append(row)
        seals[k] = digest(f)
    finish(out, "all", seals, summary(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "grade", "pred", "scores", "audit", "transport", "final", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
