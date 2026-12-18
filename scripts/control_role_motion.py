"""Check the simulator on the independent target of the single motion study design."""

import argparse
import json
from pathlib import Path

from assemble_role_motion import verify
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from trace_generated_assembly import assemble

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.xpbd import XPBDConfig

HOST = "c661533e9fbea5703c58d6c0a97a93cda2b4cff8da1044cc3600c69cb0ea9857"


def run(root, paired, refs, published):
    private(root)
    a = root / "motion_assembly"
    out = root / "motion_control"
    m, _ = inputs(a, "all", "assemble_role_motion")
    g, _ = inputs(root / "role_execution", "all", "verify_role_draw")
    if (
        digest(a / "all/done.json") != HOST
        or g["refs"] != digest(refs)
        or not m["rank"]
    ):
        raise ValueError("Changed study")
    for k, h in m["modules"].items():
        if digest(Path("sewable") / (k + ".py")) != h:
            raise ValueError("Changed module")
    p, _ = reference(cohort(paired, refs)[m["rank"] - 1])
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "assembly": HOST,
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
        "helpers": {
            **m["helpers"],
            **signature(
                ("assemble_role_motion", "score_coupled_images", "score_stitch_program")
            ),
        },
    }
    body = procedural_body()
    cfg = XPBDConfig.from_dict(m["config"])
    path = out / "pattern.npz"
    log = out / "audit.json"
    if published:
        old, files = inputs(out, "all", Path(__file__).stem)
        if old != meta or any(digest(out / k) != v for k, v in files.items()):
            raise ValueError("Changed control")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
        if not log.exists():
            if path.exists():
                raise ValueError("Unregistered trajectory")
            try:
                result = {"xpbd": assemble(p, body, cfg, 25, path)}
            except (RuntimeError, ValueError, ArithmeticError, AssertionError) as exc:
                result = {"failure": [type(exc).__name__, str(exc)[:250]]}
            record_json(log, json.loads(compact(result)))
    v = verify(out, p, body, cfg)
    raw = read(log)
    data = {
        "control_motion.csv": [
            dict(
                arm="reference",
                completed=int(v["frames"] == 240),
                exception=int("failure" in raw),
                simulated=raw.get("xpbd", {}).get("frames_simulated", 0),
                **v,
            )
        ]
    }
    if not published:
        finish(out, "all", {f.name: digest(f) for f in (path, log) if f.exists()}, data)
    for k, rows in data.items():
        if (
            published
            and not render(rows)
            == (out / "all" / k).read_bytes()
            == (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Different control")
        print(k, digest(out / "all" / k), render(rows).decode())
    print(digest(out / "all/done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
