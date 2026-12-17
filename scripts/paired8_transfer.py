"""Trace independent 8B outputs through real DXF and triangulated rest geometry."""

import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_boundary_lengths import dependencies, errors, failed
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from cross_generator_coverage import SOURCES
from draw_port_stream import checked as archive
from grade_stitch_addresses import displacement, intent_transfer
from marginal_draw import seal
from paired_endpoint import DEVELOPMENT, locked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from project_stitch_addresses import answers
from score_coupled_images import cohort
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from verify_boundary_lengths import export, triangulate

from sewable.gen.stitch_program import compact

ARMS = (
    "geometry_raw",
    "geometry_equal",
    "geometry_procedure",
    "program_raw",
    "program_equal",
    "program_procedure",
    "program_emitted",
)
PARENTS = (59, 65, 76, 58, 59, 73, 76)
STAGES = ("dxf", "mesh")
KINDS = ("seam_equal", "ease", "gather")
PLAN = Path("docs/paired8-transfer.md")


def measure(lines, truth, ops, issues, warnings):
    vals = errors(lines, truth)
    own = errors(lines, ops or [])
    if any(not math.isfinite(x) or x < 0 for x in (*vals, *own, *lines.values())):
        raise ValueError("Nonfinite result")
    return {
        "structural": int(not issues),
        "issues": len(issues),
        "warnings": int(warnings),
        "bad": sorted(failed(vals)),
        "own_bad": sorted(failed(own)),
        "peak_um": round(max(vals) * 1000),
        "peak_own_um": round(max(own, default=0) * 1000),
    }


def convert(folder, p, ops, truth, stage):
    try:
        if stage == "dxf":
            with TemporaryDirectory(dir=folder) as tmp:
                result = export(p, ops, Path(tmp) / "pattern.dxf")
        else:
            result = triangulate(p, 25)
        return measure(result[0], truth, ops, *result[1:])
    except (ArithmeticError, RuntimeError, ValueError, KeyError, AssertionError) as exc:
        return {
            "structural": 0,
            "exception": type(exc).__name__,
            "message": str(exc)[:250],
        }


def reconstruct(p, variants, policy):
    if policy == "raw":
        return p, None
    v = variants[policy]
    if "owner" in v:
        v = variants[v["owner"]]
    if v["status"] != "ok" or set(p.panels) != set(v["vertices"]):
        raise ValueError("Missing projected coordinates")
    q = p.copy()
    for k, panel in q.panels.items():
        panel.vertices[:] = v["vertices"][k]
        panel.sync_edges()
    if displacement(p, q) > 10.00001 or abs(displacement(p, q) - v["motion"]) > 1e-7:
        raise ValueError("Unexpected movement")
    return q, v["operations"]


def load_sources(val, adr, refs):
    locked(val / "graded.json", DEVELOPMENT)
    paths = {"draw8": adr / "inputs/generated", "grade8": adr / "grade/generated"}
    src = {k: inputs(v, "all", SOURCES[k][0]) for k, v in paths.items()}
    hashes = {k: digest(v / "all/done.json") for k, v in paths.items()}
    paired = val.parent / "paired"
    cases, texts, source = answers(paired, val, False)
    d, f = src["draw8"]
    g, _ = src["grade8"]
    if not (
        all(hashes[k] == SOURCES[k][1] for k in paths)
        and g["refs"] == digest(refs)
        and d["paired"] == digest(paired / "paired.json")
        and g["draw"] == digest(paths["draw8"] / "protocol.json")
        and read(paths["draw8"] / "all_source.json") == {"source": source}
        and f["all_source.json"] == digest(paths["draw8"] / "all_source.json")
    ):
        raise ValueError("Unsealed development inputs")
    raw = {}
    with (val / "grade/scores.csv").open(encoding="utf8") as handle:
        for r in csv.DictReader(handle):
            if r["method"] == "raw":
                key = (int(r["rank"]), r["arm"])
                if key in raw:
                    raise ValueError("Duplicate grade")
                raw[key] = r
    if len(raw) != 1000:
        raise ValueError("Missing raw cases")

    def get(i):
        a, b = [archive(path, src[k][1], i) for k, path in paths.items()]
        sig = {k: src[k][1][f"case_{i:03d}.json"] for k in paths}
        if b["input"] != sig["draw8"] or a["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Unpaired drawing")
        return a, b, sig

    return hashes, get, raw, cases, texts, cohort(paired, refs)


def survivors(i, draw, grade, raw, case, texts, ref):
    if any(case[k] != ref[k] for k in ("design_id", "garment_id", "images")):
        raise ValueError("Different target")
    shapes = {}
    truth = {}
    for arm in ("geometry", "program"):
        x = raw[i, arm]
        if int(x["complete"]) != grade["results"][arm + "_equal"]["complete"]:
            raise ValueError("Complete count drift")
        if not int(x["complete"]):
            continue
        p = parse_output(texts[arm][i - 1], arm)[0]
        gt, graph = reference(ref)
        mapping, info = intent_transfer(p, gt, graph)
        ops = matched_ops(mapping)
        if (
            info["n_declared"]
            or compact(info["per_stitch"]) != compact(grade["proof"][arm]["initial"])
            or not len(ops) == len(p.stitches) == len(gt.stitches) > 0
        ):
            raise ValueError("Changed transfer")
        truth[arm] = ops
        shapes[arm] = p
    ready = {}
    for name in ARMS:
        arm, policy = name.split("_")
        joint = 0
        if policy == "raw":
            x = raw[i, arm]
            if not int(x["strict"]) or int(x["t1_fail"]):
                continue
            if any(residual(shapes[arm], o) > 3 for o in truth[arm]):
                continue
        else:
            g = grade["results"][name]
            if not g["verified"]:
                continue
            if not (g["ok"] and g["complete"] and not g["t1_fail"]):
                raise ValueError("Invalid parent")
            joint = g["joint"]
        q, ops = reconstruct(shapes[arm], draw["drawings"][arm]["variants"], policy)
        if any(residual(q, o) > 3 for o in truth[arm]) or (
            joint and (not ops or any(residual(q, o) > 3 for o in ops))
        ):
            raise ValueError("Residual replay changed")
        ready[name] = (q, ops, truth[arm], joint)
    return ready


def trace(folder, ready):
    records = {}
    for name, (q, ops, truth, joint) in ready.items():
        records[name] = {
            "types": [o[0] for o in truth],
            "joint": joint,
            **{stage: convert(folder, q, ops, truth, stage) for stage in STAGES},
        }
    return records


def flags(r):
    if r is None:
        return dict.fromkeys(
            ("verified", "dxf", "mesh", "retained", "joint", "retained_joint"), 0
        )
    ok = {k: int(bool(r[k]["structural"]) and not r[k]["bad"]) for k in STAGES}
    both = ok["dxf"] * ok["mesh"]
    own = int(bool(both and all(not r[k]["own_bad"] for k in STAGES)))
    return {
        "verified": 1,
        **ok,
        "retained": both,
        "joint": r["joint"],
        "retained_joint": r["joint"] * own,
    }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing designs")
    scores = []
    details = []
    pairs = []
    values = {}
    for arm, n in zip(ARMS, PARENTS, strict=True):
        eligible = [r["outputs"][arm] for r in rows if arm in r["outputs"]]
        if len(eligible) != n:
            raise ValueError(f"Changed Verified count for {arm}: {len(eligible)}")
        v = [flags(r["outputs"].get(arm)) for r in rows]
        values[arm] = v
        totals = {k: sum(z[k] for z in v) for k in v[0]}
        if arm.endswith("_raw"):
            totals["joint"] = totals["retained_joint"] = -1
        scores.append({"arm": arm, "n": len(rows), **totals})
        for stage in STAGES:
            s = [r for r in eligible if r[stage]["structural"]]
            bad = [[r["types"][j] for j in r[stage]["bad"]] for r in s]
            if any(k not in KINDS for x in bad for k in x):
                raise ValueError("Unknown type")
            details.append(
                {
                    "arm": arm,
                    "stage": stage,
                    "eligible": n,
                    "invalid": n - len(s),
                    "exceptions": sum("exception" in r[stage] for r in eligible),
                    "warnings": sum(r[stage]["warnings"] > 0 for r in s),
                    "seams": sum(len(r["types"]) for r in s),
                    "lost": sum(bool(x) for x in bad),
                    "bad": sum(map(len, bad)),
                    "peak_um": max((r[stage]["peak_um"] for r in s), default=-1),
                    **{
                        f"{k}_{field}": sum(
                            (r["types"] if field == "total" else x).count(k)
                            for r, x in zip(s, bad, strict=True)
                        )
                        for k in KINDS
                        for field in ("total", "bad")
                    },
                }
            )
    for k in (*ARMS[:3], *ARMS[4:6]):
        for metric in ("verified", "retained", "retained_joint"):
            if metric == "retained_joint" and k.endswith("_raw"):
                continue
            pairs0 = [
                (a[metric], b[metric])
                for a, b in zip(values["program_emitted"], values[k], strict=True)
            ]
            pairs.append(
                {
                    "arm": "program_emitted",
                    "vs": k,
                    "metric": metric,
                    "n": len(rows),
                    "both": pairs0.count((1, 1)),
                    "gain": pairs0.count((1, 0)),
                    "loss": pairs0.count((0, 1)),
                    "neither": pairs0.count((0, 0)),
                }
            )
    return {
        "conversion_scores.csv": scores,
        "conversion_losses.csv": details,
        "conversion_pairs.csv": pairs,
    }


def run(val, adr, refs, root, first, published):
    private(root)
    out = root / "paired8_transfer"
    out.mkdir(exist_ok=True)
    hashes, get, raw, cases, texts, truth = load_sources(val, adr, refs)
    deps = dependencies()
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": hashes,
        "validation": DEVELOPMENT,
        "plan": digest(PLAN),
        "helpers": {
            **deps["helpers"],
            **signature(
                (
                    "audit_boundary_lengths",
                    "verify_boundary_lengths",
                    "grade_stitch_addresses",
                    "project_stitch_addresses",
                    "trace_generated_assembly",
                    "paired_endpoint",
                    "cross_generator_coverage",
                    "score_coupled_images",
                    "solve_local_seam_graph",
                    "marginal_draw",
                )
            ),
        },
        "modules": {
            **deps["modules"],
            "compile/dxf": digest(Path("sewable/compile/dxf.py")),
        },
    }
    if published:
        m, idx = inputs(out, "all", Path(__file__).stem)
        if meta != m:
            raise ValueError("Protocol drift")
    rows = []
    for i in PILOT if first else range(1, 501):
        draw, grade, sig = get(i)
        if published:
            row = archive(out, idx, i)
            if sig != row["input"]:
                raise ValueError("Broken parent")
        else:
            ready = survivors(i, draw, grade, raw, cases[i - 1], texts, truth[i - 1])
            row = {"rank": i, "input": sig, "outputs": trace(out, ready)}
        rows.append(row)
        if not published and (i % 50 == 0 or i == 120):
            print(
                "images",
                len(rows),
                "converted",
                sum(len(r["outputs"]) for r in rows),
                flush=True,
            )
    data = {} if first else tables(rows)
    if published:
        if any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed transfer results")
        print("Verified downstream reports")
    else:
        seal(out, meta, rows, first, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
