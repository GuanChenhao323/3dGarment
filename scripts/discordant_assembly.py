"""Audit XPBD on all development pairs where two projections disagree on verification."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
from check_gain_assembly import measure
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from paired8_assembly import FIELDS
from paired8_edit import SOURCE, select
from paired8_transfer import (
    flags,
    load_sources,
    parse_output,
    private,
    reconstruct,
    survivors,
)
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from trace_generated_assembly import assemble

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.xpbd import XPBDConfig, seam_alignment

PLAN = Path("docs/discordant-assembly.md")
ARCHIVE = "d9d59ce3d5d3301ae5e5e266f9aca91ba83455c02a54b9c30f64b719212bc976"
ARMS = ("emitted", "procedure")


def winners(rows):
    i = 0
    selected = {}
    count = [0, 0]
    for i, outputs in enumerate(rows, 1):
        pair = [flags(outputs.get("program_" + arm)) for arm in ARMS]
        if any(v["verified"] != v["retained"] for v in pair):
            raise ValueError("Analytic and transfer sets differ")
        for j, v in enumerate(pair):
            count[j] += v["verified"]
        if pair[0]["retained"] != pair[1]["retained"]:
            selected[i] = ARMS[pair[1]["retained"]]
    if (
        i != 500
        or count != [76, 73]
        or len(selected) != 7
        or list(selected.values()).count("emitted") != 5
    ):
        raise ValueError("Unexpected disagreement set")
    return selected


def prepare(val, adr, refs, root):
    private(root)
    src = root / "paired8_transfer"
    prior = root / "paired8_assembly"
    old, index = inputs(src, "all", "paired8_transfer")
    assembled, stored = inputs(prior, "all", "paired8_assembly")
    hashes, get, raw, cases, texts, truth = load_sources(val, adr, refs)
    cfg = XPBDConfig.from_yaml(
        "configs/xpbd_default.yaml",
        backend="warp",
        device="cpu",
        frame_cap=240,
        stop_at_static=False,
        time_cap_s=300.0,
    )
    if (
        digest(src / "all/done.json") != SOURCE
        or digest(prior / "all/done.json") != ARCHIVE
        or hashes != old["sources"]
        or any(digest(prior / k) != h for k, h in stored.items())
        or any(
            digest(Path("sewable") / (k + ".py")) != h
            for k, h in assembled["modules"].items()
        )
        or assembled["cfg"] != json.loads(compact(cfg.to_dict()))
        or assembled["spacing"] != 25
    ):
        raise ValueError("Archive mismatch")
    selected = winners(checked(src, index, i)["outputs"] for i in range(1, 501))
    _, example = select(src, index)
    if selected.get(example) != "emitted":
        raise ValueError("Selected example drift")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "sources": [SOURCE, ARCHIVE],
        "cfg": assembled["cfg"],
        "modules": assembled["modules"],
        "helpers": {
            **assembled["helpers"],
            **signature(
                (
                    "paired8_assembly",
                    "paired8_transfer",
                    "paired8_edit",
                    "trace_generated_assembly",
                    "check_gain_assembly",
                    "direct_gather_mode",
                    "diagnose_assembly_stages",
                )
            ),
        },
        "selected": [[i, k] for i, k in selected.items()],
        "example": example,
    }

    def data(i):
        d, g, sig = get(i)
        record = checked(src, index, i)
        if sig != record["input"]:
            raise ValueError("Unpaired inputs")
        winning = selected[i]
        verified = survivors(i, d, g, raw, cases[i - 1], texts, truth[i - 1])
        base = parse_output(texts["program"][i - 1], "program")[0]
        variants = d["drawings"]["program"]["variants"]
        shapes = {}
        for arm in ARMS:
            if ("program_" + arm in verified) != (arm == winning):
                raise ValueError("Verification drift")
            try:
                obj, _ = reconstruct(base, variants, arm)
            except (KeyError, ValueError):
                if arm == winning:
                    raise
                shapes[arm] = None
                continue
            if [(t.a, t.b) for t in obj.stitches] != [
                (t.a, t.b) for t in base.stitches
            ]:
                raise ValueError("Changed stitching")
            shapes[arm] = obj
        return shapes

    return meta, cfg, data


def trial(folder, p, body, cfg, frozen):
    path = folder / "pattern.npz"
    audit = folder / "audit.json"
    if not audit.is_file():
        if frozen or path.exists():
            raise ValueError("Missing trajectory receipt")
        folder.mkdir(exist_ok=True)
        if p is None:
            result = {"failure": "missing_projection"}
        else:
            try:
                result = {"xpbd": assemble(p, body, cfg, 25, path)}
            except (ValueError, ArithmeticError, RuntimeError) as exc:
                result = {"failure": type(exc).__name__, "message": str(exc)[:200]}
        record_json(audit, json.loads(compact(result)))
    proof = read(audit)
    files = {"audit.json": digest(audit)}
    state = None
    if "xpbd" in proof:
        files["pattern.npz"] = digest(path)
        v = proof["xpbd"]
        if files["pattern.npz"] != v["sha256"]:
            raise ValueError("Stale trajectory")
        if v["frames_simulated"] == 240 and v["stopped_by"] == "frame_cap":
            state = measure(folder, p, body, cfg)
            mesh = mesh_pattern(p, 25, use_triangle=True)
            with np.load(path, allow_pickle=False) as data:
                final = data["final"]
                mean, high = seam_alignment(final, mesh)
                edges = mesh.edges()

                def lengths(v):
                    return np.linalg.norm(v[edges[:, 1]] - v[edges[:, 0]], axis=1)

                strain = np.abs(
                    lengths(final) / np.maximum(lengths(data["rest"]), 1e-9) - 1
                )
                if (
                    round(1e6 * float(np.percentile(strain, 95)))
                    != state["strain95_ppm"]
                    or round(1000 * float(np.mean(mean))) != state["seam_mean_um"]
                    or round(1000 * float(np.max(high))) != state["seam_max_um"]
                ):
                    raise ValueError("Stored strain or gap mismatch")
    return files, state


def tables(rows):
    summaries = []
    changes = []
    for label, group in (
        ("all", rows),
        ("additional", [r for r in rows if not r["previous"]]),
    ):
        for mode in ("verified", "emitted"):
            pairs = []
            for r in group:
                a, b = (r[k] for k in ARMS)
                if mode == "verified" and r["winner"] == "procedure":
                    a, b = b, a
                pairs.append((a, b))
            for idx, name in enumerate(
                (mode, "unverified" if mode == "verified" else "procedure")
            ):
                vals = [p[idx] for p in pairs if p[idx] is not None]
                summaries.append(
                    {
                        "cohort": label,
                        "method": name,
                        "n": len(group),
                        "complete": len(vals),
                        "converged": sum(v["converged"] for v in vals),
                        "clear": sum(v["f239_remote"] == 0 for v in vals),
                        "clear_and_converged": sum(
                            v["converged"] and v["f239_remote"] == 0 for v in vals
                        ),
                        "no_inside": sum(v["inside"] == 0 for v in vals),
                    }
                )
            both = [(a, b) for a, b in pairs if a is not None and b is not None]
            for k in FIELDS:
                if k in ("frames", "converged"):
                    continue
                a1 = [a[k] for a, b in both]
                b1 = [b[k] for a, b in both]
                diff = [a - b for a, b in zip(a1, b1, strict=True)]
                changes.append(
                    {
                        "cohort": label,
                        "first": mode,
                        "metric": k,
                        "n": len(group),
                        "paired": len(diff),
                        "lower": sum(t < 0 for t in diff),
                        "equal": diff.count(0),
                        "higher": sum(t > 0 for t in diff),
                        "median_first": median(a1) if diff else "",
                        "median_other": median(b1) if diff else "",
                        "median_difference": median(diff) if diff else "",
                    }
                )
    return {"discordant_assembly.csv": summaries, "discordant_differences.csv": changes}


def run(val, adr, refs, root, first, published):
    meta, cfg, prepare_pair = prepare(val, adr, refs, root)
    out = root / "discordant_assembly"
    out.mkdir(exist_ok=True)
    if published or not first:
        prev, stored = inputs(out, "all" if published else "first", Path(__file__).stem)
        if prev != meta or any(digest(out / k) != v for k, v in stored.items()):
            raise ValueError("Previous run changed")
    else:
        record_json(out / "protocol.json", meta)
    chosen = meta["example"]
    pairs = sorted(meta["selected"], key=lambda p: (p[0] == chosen, p[0]))
    body = procedural_body()
    rows = []
    files = {}
    for j, (i, winner) in enumerate(pairs[:1] if first else pairs):
        shapes = prepare_pair(i)
        pair = {"rank": i, "winner": winner, "previous": i == chosen}
        for arm in ARMS:
            previous = i == chosen
            key = f"{j:02d}_{arm}"
            folder = (
                root / "paired8_assembly" / ("parent" if arm == "emitted" else arm)
                if previous
                else out / key
            )
            checks, state = trial(folder, shapes[arm], body, cfg, previous or published)
            if not previous:
                files.update({key + "/" + k: v for k, v in checks.items()})
            pair[arm] = state
            print(j + 1, arm, "complete" if state else "incomplete", flush=True)
        rows.append(pair)
    result = out / ("pilot.json" if first else "outcomes.json")
    rows = json.loads(compact(rows))
    if published:
        if read(result) != rows:
            raise ValueError("Replayed metrics changed")
    else:
        if not first and read(out / "pilot.json") != rows[:1]:
            raise ValueError("Pilot metrics changed")
        record_json(result, rows)
    files[result.name] = digest(result)
    extra = {} if first else tables(rows)
    if not published:
        finish(out, "first" if first else "all", files, extra)
    part = "first" if first else "all"
    for name, table in extra.items():
        p = out / part / name
        if render(table) != p.read_bytes() or (
            published and p.read_bytes() != Path("reports", name).read_bytes()
        ):
            raise ValueError("Aggregate table changed")
        print(name, digest(p))
    print(digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
