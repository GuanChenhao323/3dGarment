"""Post hoc image shift on reference positions. Aligned results must replay."""

import json
import sys
from collections import Counter
from pathlib import Path

import torch
from audit_prefix_addresses import analyze
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_joint_assignment import infer, load
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_assignment import positional
from stitch_topology import structure
from train_joint_assignment import MODES


def run(features, data, serial, plain, fit, paired, refs, probe, grade, out):
    if (
        read(grade / "protocol.json")["probe"] != digest(probe / "protocol.json")
        or read(grade / "protocol.json")["refs"] != digest(refs)
        or read(grade / "protocol.json")["code"]
        != digest(Path(__file__).with_name("score_joint_assignment.py"))
    ):
        raise ValueError("Wrong score archive")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models, x, cfg = load(features, data, serial, plain, fit, False)
    if cfg["paired"] != digest(paired / "paired.json"):
        raise ValueError("Split mismatch")
    gf, pf = sealed(grade, "all"), sealed(probe, "all")
    prior = [checked(grade, gf, i + 1) for i in range(500)]
    ts = [checked(probe, pf, i + 1)["actions"]["all"] for i in range(500)]
    cases = cohort(paired, refs)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "grade": digest(grade / "all/done.json"),
            "model": digest(fit / "done.json"),
            "probe": digest(probe / "all/done.json"),
            "refs": digest(refs),
            "shift": 1,
        },
    )
    stamp = digest(out / "protocol.json")
    counts = {}
    files = {}
    shifted = x.roll(1, 0)
    for start in range(0, 500, 8):
        block = ts[start : start + 8]
        for arm, z in (("aligned", x), ("shifted", shifted)):
            results = infer(models, z[start : start + 8], block)
            for j, (r, t) in enumerate(zip(results, block, strict=True), start):
                old = prior[j]
                if arm == "aligned" and any(r[k] != old["actions"][k] for k in MODES):
                    raise ValueError("Different predictions")
                if arm == "shifted":
                    f = out / f"case_{j + 1:03d}.json"
                    record_json(f, {"source": stamp, "rank": j + 1, "actions": r})
                    files[f.name] = digest(f)
                target = structure(json.loads(cases[j]["geometry_text"]))
                for m in MODES:
                    v = analyze(r[m], t, target)
                    local = positional(t, r[m])
                    for group in ["total", "unseen" if old["unseen"] else "seen"] + (
                        ["new_order"] if old["novel"] else []
                    ):
                        counts.setdefault((group, arm + "_" + m), Counter()).update(
                            {
                                "n": 1,
                                "oriented": v["oriented"],
                                "exact": v["exact"],
                                "changed": int(r[m] != old["actions"][m]),
                                **local,
                            }
                        )
    finish(
        out,
        "all",
        files,
        {
            "summary.csv": [
                {"support": k, "method": m, **dict(v)}
                for (k, m), v in sorted(counts.items())
            ]
        },
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
