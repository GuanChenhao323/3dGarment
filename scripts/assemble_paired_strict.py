"""Within-design CPU XPBD comparisons of both generators on shared clean gains."""

import argparse
import json
from pathlib import Path

from check_gain_assembly import measure
from check_plan_evidence import render
from close_program_balance import restore
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_paired_strict import PICKS
from paired8_assembly import summarize
from paired8_transfer import flags
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from score_stitch_program import parse_output
from seam_fragments import signature
from summarize_paired_strict import SCORES
from trace_generated_assembly import assemble

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.xpbd import XPBDConfig

PLAN = Path("docs/paired-strict-assembly.md")
CONVERTED = "483582e47e81239d61a050246b85ed843bcd4a0ae121f56f8b1a82813d3b02a4"
ARMS = {"geometry": "procedure_40", "program": "emitted_40"}


def eligible(g, c):
    for arm, m in ARMS.items():
        z = g["arms"][arm]["rows"]
        if (
            z["raw"]["cut"]
            or z["raw"]["clean"]
            or not z[m]["clean"]
            or not z[m]["swaps"]
            or not flags(c["records"].get(arm + "_" + m))["retained"]
        ):
            return False
    return True


def pick(rows):
    good = [r for r in rows if r["ok"]]
    first = {}
    for r in good:
        first.setdefault(r["topology"], r["rank"])
    return list(first.values())[:3], len(good), len(first)


def session(out, p, cfg, body, published):
    audit = out / "audit.json"
    path = out / "pattern.npz"
    if not audit.exists():
        if published or path.exists():
            raise ValueError("Missing sealed assembly")
        out.mkdir(exist_ok=True, parents=True)
        try:
            result = {"xpbd": assemble(p, body, cfg, 25, path)}
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            result = {"failure": type(exc).__name__, "message": str(exc)[:200]}
        record_json(audit, json.loads(compact(result)))
    record = read(audit)
    files = {"audit.json": digest(audit)}
    state = None
    if "xpbd" in record:
        x = record["xpbd"]
        files["pattern.npz"] = digest(path)
        if files["pattern.npz"] != x["sha256"]:
            raise ValueError("Changed trajectory")
        if x["frames_simulated"] == 240 and x["stopped_by"] == "frame_cap":
            state = measure(out, p, body, cfg)
    return files, state


def run(val, root, first, published):
    src = root / "edge_balance/paired_strict"
    paths = [src, src / "grade", src / "conversion"]
    scripts = ["draw_paired_strict", "grade_paired_strict", "transfer_paired_strict"]
    locks = [PICKS, SCORES, CONVERTED]
    if [digest(d / "all/done.json") for d in paths] != locks:
        raise ValueError("Changed inputs")
    (dm, di), (_, gi), (cm, ci) = [
        inputs(d, "all", s) for d, s in zip(paths, scripts, strict=True)
    ]
    _, texts, sig = answers(val.parent / "paired", val, False)
    if sig != dm["validation"]:
        raise ValueError("Changed predictions")
    rows = []
    for i in range(1, 501):
        g = checked(paths[1], gi, i)
        c = checked(paths[2], ci, i)
        name = f"case_{i:03d}.json"
        if c["input"] != [di[name], gi[name]] or g["input"][0] != di[name]:
            raise ValueError("Different ranks")
        rows.append({"rank": i, "topology": g["topology"], "ok": eligible(g, c)})
    ids, n, groups = pick(rows)
    cfg = XPBDConfig.from_yaml(
        "configs/xpbd_default.yaml",
        backend="warp",
        device="cpu",
        frame_cap=240,
        stop_at_static=False,
        time_cap_s=300.0,
    )
    body = procedural_body()
    out = src / "assembly"
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Home only")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "locks": locks,
        "plan": digest(PLAN),
        "selected": ids,
        "eligible": n,
        "groups": groups,
        "cfg": cfg.to_dict(),
        "helpers": {
            **cm["helpers"],
            **signature(
                (
                    "transfer_paired_strict",
                    "check_gain_assembly",
                    "paired8_assembly",
                    "trace_generated_assembly",
                    "diagnose_assembly_stages",
                )
            ),
        },
        "modules": {
            **cm["modules"],
            **{
                k: digest(Path("sewable/pipeline") / (k + ".py"))
                for k in ("body", "place", "xpbd", "xpbd_warp")
            },
        },
    }
    meta = json.loads(compact(meta))
    print("Shared gains", n, "topologies", groups, "selected", len(ids), flush=True)
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != meta or any(digest(out / k) != v for k, v in idx.items()):
            raise ValueError("Changed assembly")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
        if not first:
            _, idx = inputs(out, "first", Path(__file__).stem)
            if any(digest(out / k) != v for k, v in idx.items()):
                raise ValueError("Pilot drift")
    files = {}
    results = []
    for j, i in enumerate(ids, 1):
        d = checked(src, di, i)
        for arm, m in ARMS.items():
            if first and (j != 1 or arm != "geometry"):
                continue
            p = parse_output(texts[arm][i - 1], arm)[0]
            a = d["arms"][arm]
            key = a["choices"][m]["shape"]
            q = restore(p, a["shapes"][key]["vertices"])
            for role, shape in (("raw", p), ("selected", q)):
                label = f"pair{j}_{arm}_{role}"
                local, state = session(out / label, shape, cfg, body, published)
                files.update({label + "/" + k: v for k, v in local.items()})
                results.append({"pair": j, "drawing": role, **summarize(arm, state)})
                print(label, "checked" if state else "incomplete", flush=True)
    t = {
        "paired_drawing_eligibility.csv": [
            {"n": 500, "eligible": n, "groups": groups, "selected": len(ids)}
        ]
    }
    if results:
        t["paired_drawing_assembly.csv"] = results
    if published:
        if any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed assembly tables")
        print("Verified paired 3D outcomes")
    else:
        finish(out, "first" if first else "all", files, {} if first else t)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("val", type=Path)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
