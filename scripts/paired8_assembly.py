"""Follow the preselected 8B common drawing, edit and source through CPU XPBD."""

import argparse
import json
from pathlib import Path

from check_gain_assembly import measure
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from paired8_edit import context, solve_local
from paired8_transfer import parse_output, reconstruct, reference
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from trace_generated_assembly import assemble

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.xpbd import XPBDConfig

EDIT = "ddf84d241b22f41ca2481232198b149c89827efb6e5a2999e910e63cda4f9ee3"
ARMS = ("parent", "procedure", "edited", "reference")
FIELDS = (
    "vertices",
    "faces",
    "frames",
    "start_remote",
    "f40_remote",
    "f239_remote",
    "start_inside",
    "inside",
    "drop_um",
    "seam_mean_um",
    "seam_max_um",
    "strain95_ppm",
    "converged",
)


def prepare_inputs(val, adr, refs, root):
    src = root / "paired8_edit_json"
    m, idx = inputs(src, "all", "paired8_edit")
    a, f, targets, chosen, prepare = context(val, adr, refs, root)
    if not (
        digest(src / "all/done.json") == EDIT
        and m["assembly"] == chosen
        and targets == m["selected"]
        and m["plan"] == digest(Path("docs/paired8-edit.md"))
    ):
        raise ValueError("Wrong preselection")
    old = checked(src, idx, targets.index(chosen) + 1)
    p, j, rules, t, d, text, ref = prepare(chosen)
    if not (
        old["parent"] == chosen
        and old["input"] == f[f"case_{chosen:03d}.json"]
        and old["target"] == j
        and compact(t) == compact(old["truth"])
    ):
        raise ValueError("Edit drift")
    q = solve_local(p, rules["emitted"])
    for k, obj in (("parent", p), ("emitted", q)):
        v = old["methods"][k]
        if compact(v["rules"]) != compact(rules[k]) or v["coordinates"] != {
            n: x.vertices.tolist() for n, x in obj.panels.items()
        }:
            raise ValueError("Changed analytic pattern")
    base = parse_output(text, "program")[0]
    proc, _ = reconstruct(base, d["drawings"]["program"]["variants"], "procedure")
    return (
        {"parent": p, "procedure": proc, "edited": q, "reference": reference(ref)[0]},
        m,
        a,
    )


def summarize(name, metrics):
    return {
        "arm": name,
        "ran": int(metrics is not None),
        **{k: metrics[k] if metrics is not None else -1 for k in FIELDS},
    }


def run(val, adr, refs, root, first, published):
    shapes, m, a = prepare_inputs(val, adr, refs, root)
    cfg = XPBDConfig.from_yaml(
        "configs/xpbd_default.yaml",
        backend="warp",
        device="cpu",
        frame_cap=240,
        stop_at_static=False,
        time_cap_s=300.0,
    )
    out = root / "paired8_assembly"
    out.mkdir(exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "source": EDIT,
        "plan": m["plan"],
        "cfg": cfg.to_dict(),
        "spacing": 25,
        "helpers": {
            **m["helpers"],
            **signature(
                ("paired8_edit", "check_gain_assembly", "diagnose_assembly_stages")
            ),
        },
        "modules": {
            **a["modules"],
            **{
                k: digest(Path("sewable") / (k + ".py"))
                for k in (
                    "pipeline/xpbd",
                    "pipeline/xpbd_warp",
                    "pipeline/body",
                    "pipeline/place",
                )
            },
        },
    }
    meta = json.loads(compact(meta))
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        if prev != meta or any(digest(out / k) != v for k, v in f.items()):
            raise ValueError("Trajectory drift")
    else:
        record_json(out / "protocol.json", meta)
        if not first:
            _, f = inputs(out, "first", Path(__file__).stem)
            if any(digest(out / k) != v for k, v in f.items()):
                raise ValueError("Pilot drift")
    files = {}
    rows = []
    body = procedural_body()
    for k in ARMS[:1] if first else ARMS:
        p = shapes[k]
        folder = out / k
        folder.mkdir(exist_ok=True)
        path = folder / "pattern.npz"
        audit = folder / "audit.json"
        if not audit.exists():
            if published or path.exists():
                raise ValueError("Unsealed trajectory")
            try:
                result = {"xpbd": assemble(p, body, cfg, 25, path)}
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                result = {"failure": type(exc).__name__, "message": str(exc)[:200]}
            record_json(audit, json.loads(compact(result)))
        files[k + "/audit.json"] = digest(audit)
        v = read(audit)
        state = None
        if "xpbd" in v:
            files[k + "/pattern.npz"] = digest(path)
            if v["xpbd"]["sha256"] != digest(path):
                raise ValueError("Trajectory mismatch")
            if (
                v["xpbd"]["frames_simulated"] == 240
                and v["xpbd"]["stopped_by"] == "frame_cap"
            ):
                state = measure(folder, p, body, cfg)
        rows.append(summarize(k, state))
        print(k, "checked" if state else "incomplete", flush=True)
    name = "transfer_assembly.csv"
    if published:
        if any(
            render(rows) != p.read_bytes()
            for p in (out / "all" / name, Path("reports") / name)
        ):
            raise ValueError("Published contact counts changed")
        print("Replayed all contact counts")
    else:
        finish(out, "first" if first else "all", files, {} if first else {name: rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
