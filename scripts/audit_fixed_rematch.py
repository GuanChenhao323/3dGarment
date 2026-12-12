"""Replay both fixed-direction implementations on F1 disagreements, without changing the scorer."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from free_boundary_lengths import restore
from predict_stitch_program import digest, read, record_json
from probe_free_boundary import sources
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from shared_lengths import materialize
from summarize_visual_mates import write

from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.gen.stitch_program import compact


def vector(q):
    data = []
    for name, panel in sorted(q.panels.items()):
        data.extend(panel.vertices.flatten())
        for e in panel.edges:
            data.extend(np.asarray(e.pts).flatten())
            data.append(getattr(e, "radius", 0.0))
    return np.asarray(data, dtype=float)


def score(q, gt, expected):
    v = panel_iou_cd(q, gt)
    f = stitch_f1(q, gt, matching=v)
    if (
        round(1e6 * f["f1"]) != expected["f1_ppm"]
        or round(1e6 * v["iou_mean"]) != expected["iou_ppm"]
    ):
        raise ValueError("Rematch not reproduced")
    return sorted((a, b) for a, b, _ in v["matching"]["pairs"])


def run(paired, refs, pred, original, solved, score_dir, comparison, variants, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    stream, lock = sources(pred, original, solved, False)
    cases = cohort(paired, refs)
    chk = read(comparison / "both/all/protocol.json")
    cfg = read(variants / "protocol.json")
    seals = {k: read(variants / k / "all/done.json") for k in ("solve", "rematch")}
    if (
        cfg["source"] != lock["source"]
        or chk["solved"] != lock["source"]
        or cfg["helpers"] != signature(cfg["helpers"])
        or cfg["code"] != digest(Path(__file__).with_name("run_free_boundary.py"))
        or any(
            s["config"] != digest(variants / "protocol.json") for s in seals.values()
        )
        or read(original / "protocol.json")["refs"] != digest(refs)
    ):
        raise ValueError("Changed trial")
    details = []
    counts = Counter(
        n=0,
        valid=0,
        rejected=0,
        t2_changed=0,
        verified_changed=0,
        f1_changed=0,
        iou_changed=0,
        vertex_gt_1em6=0,
        f1_and_vertex_gt_1em6=0,
        replayed=0,
        panel_pair_changed=0,
        within_1em9=0,
    )
    for i, (d, _) in enumerate(stream, 1):
        name = f"case_{i:03d}.json"
        if (
            digest(solved / name) != lock["files"][name]
            or digest(score_dir / name) != chk["inputs"][name][1]
            or any(
                digest(variants / k / name) != seal["files"][name]
                for k, seal in seals.items()
            )
        ):
            raise ValueError("Changed case")
        a = read(score_dir / name)["shared"]["visual_program"]
        b = read(variants / "rematch" / name)["fixed_again"]
        counts["n"] += 1
        if a["valid"] != b["valid"]:
            raise ValueError("Different outputs")
        if not a["valid"]:
            counts["rejected"] += 1
            continue
        counts["valid"] += 1
        for k, prefix in (
            ("t2", "t2"),
            ("verified", "verified"),
            ("iou_ppm", "iou"),
            ("f1_ppm", "f1"),
        ):
            counts[prefix + "_changed"] += int(a[k] != b[k])
        s = read(solved / name)["paths"]["visual_program"]["step"]
        t = read(variants / "solve" / name)["paths"]["fixed_again"]["step"]
        p = parse_output(compact(d["geometry"]), "geometry")[0]
        u = materialize(p, **s)
        v = restore(p, **t)
        motion = max(
            float(abs(u.panels[k].vertices - v.panels[k].vertices).max())
            for k in p.panels
        )
        counts["vertex_gt_1em6"] += int(motion > 1e-6)
        if a["f1_ppm"] == b["f1_ppm"]:
            continue
        gt, _ = reference(cases[i - 1])
        x = score(u, gt, a)
        y = score(v, gt, b)
        delta = float(abs(vector(u) - vector(v)).max())
        counts["replayed"] += 1
        counts["panel_pair_changed"] += int(x != y)
        counts["within_1em9"] += int(delta <= 1e-9)
        counts["f1_and_vertex_gt_1em6"] += int(motion > 1e-6)
        details.append(
            {"rank": i, "delta_mm": delta, "motion_mm": motion, "changed": x != y}
        )
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "solver": digest(variants / "protocol.json"),
            "source": digest(comparison / "both/all/protocol.json"),
            "cases": details,
        },
    )
    write(out / "summary.csv", [dict(counts)])
    print(dict(counts), max((e["delta_mm"] for e in details), default=0), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "pred",
        "original",
        "solved",
        "score_dir",
        "comparison",
        "variants",
        "out",
    ):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
