"""CPU replay of the four Tied gains and one paired-count refinement."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
from audit_assembly_height import bottom
from check_plan_evidence import render
from diagnose_assembly_stages import intersections
from predict_stitch_program import digest, read, record_json

from experiments.structure import tied_mesh_diagnosis as prev
from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import check_mesh, mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.seam_sampling import mesh_with_counts, plans
from sewable.pipeline.xpbd import (
    XPBDConfig,
    build_constraints,
    seam_alignment,
    simulate,
)

STUDY = "tied_answer_xpbd"
SOURCE = "4324688f7667d911d709d984f720c9f6f53a5c550e898081fa09469f2e706d41"
REPORT = "tied_answer_xpbd.csv"
FIELDS = (
    "start",
    "frame40",
    "final",
    "fall",
    "inside",
    "mean_gap_um",
    "max_gap_um",
    "strain95_ppm",
    "vertices",
)


def select(base):
    return base["hh"] is None and base["aa"] is not None


def make_mesh(p, ops, refined):
    if not all("translation" in panel.placement for panel in p.panels.values()):
        raise ValueError("Missing placement")
    if refined:
        schedules = plans(p, ops)
        if (
            sum(schedules["program"].values()) - sum(schedules["standard"].values())
            != 16
        ):
            raise ValueError("Different boundary budget")
        m = mesh_with_counts(p, schedules["program"], 25, True)
    else:
        m = mesh_pattern(p, 25, True)
    if check_mesh(m, p):
        raise ValueError("Mesh failed")
    m.x = place_metadata(m, p)
    return m


def save(folder, m, body, cfg):
    path = folder / "trajectory.npz"
    if path.exists():
        raise ValueError("Missing trajectory receipt")
    start = m.x.copy()
    result = simulate(m, body, cfg)
    summary = result.summary()
    tmp = folder / "writing.npz"
    try:
        np.savez_compressed(
            tmp,
            rest=m.rest_2d,
            faces=m.faces,
            panels=m.vertex_panel,
            start=start,
            frames=np.asarray(result.frames),
            history=np.asarray(result.positions),
            final=result.final,
        )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return {
        "frames": summary["frames_simulated"],
        "stop": result.meta["stopped_by"],
        "sha": digest(path),
    }


def verify(path, m, body, cfg, receipt):
    if receipt.get("error"):
        return None
    if digest(path) != receipt["sha"]:
        raise ValueError("Trajectory changed")
    with np.load(path, allow_pickle=False) as t:
        for key, val in (
            ("rest", m.rest_2d),
            ("faces", m.faces),
            ("panels", m.vertex_panel),
            ("start", m.x),
        ):
            np.testing.assert_array_equal(t[key], val)
        if receipt["frames"] != 240 or receipt["stop"] != "frame_cap":
            return None
        v = t["final"]
        if not np.isfinite(v).all():
            return None
        frames = list(t["frames"])
        history = t["history"]
        np.testing.assert_array_equal(
            history[frames.index(239)], v.astype(history.dtype)
        )
        nodes = build_constraints(m, cfg).node

        def hits(x):
            return int(intersections(x, m, nodes)[1])

        e = m.edges()

        def lengths(x):
            return np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1)

        strain = np.abs(lengths(v) / np.maximum(lengths(m.rest_2d), 1e-9) - 1)
        gap, high = seam_alignment(v, m)
        return {
            "start": hits(m.x),
            "frame40": hits(history[frames.index(40)]),
            "final": hits(v),
            "fall": int(v[:, 1].max() < bottom(body)),
            "inside": int((body.sdf(v) < 0).sum()),
            "mean_gap_um": round(1000 * float(np.mean(gap))),
            "max_gap_um": round(1000 * float(np.max(high))),
            "strain95_ppm": round(1e6 * float(np.percentile(strain, 95))),
            "vertices": int(m.n_vertices),
        }


def trial(folder, p, ops, body, cfg, refined, frozen):
    f = folder / "status.json"
    if not f.exists():
        if frozen:
            raise ValueError("Missing run")
        folder.mkdir(exist_ok=True)
        try:
            status = save(folder, make_mesh(p, ops, refined), body, cfg)
        except (RuntimeError, ArithmeticError, ValueError) as exc:
            if (folder / "trajectory.npz").exists():
                raise
            status = {"error": type(exc).__name__, "message": str(exc)[:180]}
        record_json(f, json.loads(compact(status)))
    receipt = read(f)
    score = (
        None
        if "error" in receipt
        else verify(
            folder / "trajectory.npz", make_mesh(p, ops, refined), body, cfg, receipt
        )
    )
    return {"receipt": digest(f), "score": score}


def tables(rows):
    output = []
    for label, a, b in (("standard", "hh", "aa"), ("refinement", "aa", "refined")):
        sample = [(r[a]["score"], r[b]["score"]) for r in rows if b in r]
        paired = [(x, y) for x, y in sample if x is not None and y is not None]
        for k in FIELDS:
            z = [y[k] - x[k] for x, y in paired]
            output.append(
                {
                    "contrast": label,
                    "metric": k,
                    "scheduled": len(sample),
                    "baseline_complete": sum(x is not None for x, _ in sample),
                    "variant_complete": sum(y is not None for _, y in sample),
                    "paired": len(z),
                    "before_sum": sum(x[k] for x, y in paired),
                    "after_sum": sum(y[k] for x, y in paired),
                    "lower": sum(d < 0 for d in z),
                    "tied": z.count(0),
                    "higher": sum(d > 0 for d in z),
                    "twice_median_difference": int(2 * median(z)) if z else "NA",
                }
            )
    return output


def run(root, paired, refs, full, published):
    prev.store.private(root)
    path = root / STUDY
    archive = root / prev.STUDY / "full.json"
    if digest(archive) != SOURCE:
        raise ValueError("Different sample diagnosis")
    cfg = XPBDConfig.from_yaml(
        "configs/xpbd_default.yaml",
        backend="warp",
        device="cpu",
        frame_cap=240,
        stop_at_static=False,
        time_cap_s=300.0,
    )
    body = procedural_body()
    cases = [
        (i, base, restore)
        for i, base, restore in prev.parents(root, paired, refs)
        if select(base)
    ]
    refined = [i for i, base, _ in cases if not prev.prev.flags(base["aa"])["mesh"]]
    if len(cases) != 4 or len(refined) != 1:
        raise ValueError("Changed population")
    tag = {
        "code": digest(Path(__file__)),
        "parent": SOURCE,
        "cases": [i for i, _, _ in cases],
        "refined": refined,
        "cfg": json.loads(compact(cfg.to_dict())),
        "spec": digest(Path("docs/answer-assembly.md")),
        "sources": {
            k: digest(Path(k))
            for k in (
                "sewable/pipeline/xpbd.py",
                "sewable/pipeline/mesh.py",
                "sewable/pipeline/place.py",
                "sewable/pipeline/seam_sampling.py",
                "sewable/pipeline/body.py",
                "scripts/diagnose_assembly_stages.py",
                "experiments/structure/tied_mesh_diagnosis.py",
            )
        },
    }
    proto = path / "protocol.json"
    if not published and not full:
        path.mkdir(exist_ok=True)
        if not proto.exists():
            record_json(proto, tag)
    if read(proto) != tag:
        raise ValueError("Protocol drift")
    rows = []
    for n, (i, base, restore) in enumerate(cases if full else cases[:1]):
        row = {"rank": i}
        for arm in ("hh", "aa", "refined") if i in refined else ("hh", "aa"):
            print("Pair", n + 1, arm, flush=True)
            p, ops, _ = restore("aa" if arm == "refined" else arm)
            row[arm] = trial(
                path / f"pair_{n + 1}_{arm}",
                p,
                ops,
                body,
                cfg,
                arm == "refined",
                published or (full and n == 0),
            )
        rows.append(row)
        if full and n == 0 and read(path / "pilot.json")["rows"] != rows:
            raise ValueError("Pilot changed")
    f = path / ("full.json" if full else "pilot.json")
    data = {"protocol": digest(proto), "rows": rows}
    if not published and not f.exists():
        record_json(f, data)
    if read(f) != data:
        raise ValueError("Score drift")
    print(digest(f), flush=True)
    if full:
        out = render(tables(rows))
        if published and out != Path("reports", REPORT).read_bytes():
            raise ValueError("Aggregate changed")
        print(out.decode("ascii"), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
