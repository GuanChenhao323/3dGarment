"""Select between two frozen 8B drawings without using evaluation data."""

import argparse
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_endpoint import locked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import ERRORS, answers, displacement, pair, parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from experiments.structure import evaluate_walk as base
from experiments.structure import signed_panels as alg
from sewable.eval.metrics import _geoms, chamfer_2d

DRAW = "31c9ba51db699c016a9cdd43bcf3fbdc1a6bbe408788bf33a446d0708c48a6bd"
SPEC = Path("docs/choose_drawing.md")
STUDY = "choose_drawing"
ARMS = ("geometry", "program")
POLICIES = {
    "equal": ("equal", "equal"),
    "lookup": ("procedure", "procedure"),
    "mixed": ("procedure", "emitted"),
}
NAMES = (*ARMS, *POLICIES, "pose", "mixed_pose")


def collision(p):
    panels = _geoms(p, 2.0, "centroid")
    x = alg.descriptors(p, panels)
    risk = 0.0
    for i, u in enumerate(panels):
        for j, v in enumerate(panels[:i]):
            c, n = np.linalg.norm(x[i] - x[j], axis=1)
            d = 0.1 * c + 10 * n
            risk = max(risk, float(d / (d + 3 + chamfer_2d(u.samples, v.samples))))
    return risk


def measure(text, arm, draw):
    try:
        p, emitted, _ = parse_output(text, arm)
    except ERRORS as e:
        if draw != {"invalid": str(e)}:
            raise ValueError("Changed rejection") from e
        return None
    out = {"risk": collision(p), "panels": len(p.panels)}
    for name in (
        ("equal", "procedure", "emitted")
        if arm == "program"
        else ("equal", "procedure")
    ):
        r = draw["variants"][name]
        if "owner" in r:
            r = draw["variants"][r["owner"]]
        if r["status"] != "ok":
            if r["status"] not in ("solver_failed", "relation_rejected"):
                raise ValueError("Unknown rejection")
            out[name] = None
            continue
        ops = r["operations"]
        if name == "emitted" and ops != emitted:
            raise ValueError("Different relations")
        if not ops or [pair(*op[1:3]) for op in ops] != sorted(
            pair(s.a, s.b) for s in p.stitches
        ):
            raise ValueError("Wrong seams")
        q = p.copy()
        for k, v in q.panels.items():
            v.vertices[:] = r["vertices"][k]
            v.sync_edges()
        motion = displacement(p, q)
        if not motion <= 10.00001 or abs(motion - r["motion"]) > 1e-7:
            raise ValueError("Motion")
        excess = sum(max(0.0, residual(p, x) - 3) for x in ops)
        bad = sum(int(residual(q, x) > 3) for x in ops)
        out[name] = {
            "n": len(ops),
            "bad": bad,
            "initial": float(excess / len(ops)),
            "motion": motion,
        }
    return out


def key(v, policy, index):
    if v is None:
        return (1,)
    if policy == "pose":
        return 0, v["risk"]
    role = POLICIES["mixed" if policy == "mixed_pose" else policy][index]
    s = v[role]
    if s is None:
        return (1,)
    return (
        0,
        s["bad"] / s["n"],
        v["risk"] if policy == "mixed_pose" else 0,
        s["initial"],
        s["motion"],
    )


def select(pair_data):
    return {
        k: ARMS.index(k)
        if k in ARMS
        else int(key(pair_data[1], k, 1) < key(pair_data[0], k, 0))
        for k in NAMES
    }


def run(root, paired, validation, draw, published):
    private(root)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    parent = locked(draw / "all/done.json", DRAW)
    cases, texts, seal = answers(paired, validation, False)
    meta = read(draw / "protocol.json")
    if (
        digest(draw / "protocol.json") != parent["source"]
        or meta["inputs"] != digest(validation / "inputs.json")
        or meta["paired"] != digest(paired / "paired.json")
        or meta["calibration"]
    ):
        raise ValueError("Wrong archive")
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "draw": DRAW,
        "validation": seal,
        "alg": digest(Path(alg.__file__)),
        "helpers": signature(
            (
                "score_coupled_images",
                "project_stitch_addresses",
                "score_stitch_program",
                "solve_local_seam_graph",
                "repair_rectangular_panels",
            )
        ),
        "metrics": digest(Path("sewable/eval/metrics.py")),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            r = checked(draw, parent["files"], i)
            if r["rank"] != i or r["design"] != cases[i - 1]["design_id"]:
                raise ValueError("Wrong drawing")
            vals = [measure(texts[k][i - 1], k, r["drawings"][k]) for k in ARMS]
            obj = {
                "rank": i,
                "source": digest(out / "protocol.json"),
                "input": parent["files"][f.name],
                "values": vals,
                "choices": select(vals),
            }
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different selection")
            files[f.name] = digest(f)
            if i % 50 == 0:
                print(i, flush=True)
        if not published:
            finish(out, part, files)
        base.check(out, part)
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "validation", "draw"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
