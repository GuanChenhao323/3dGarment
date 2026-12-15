"""Follow frozen first-address ease edits on all full-instruction gains, including failures."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

from activate_draft_ease import MODES, POLICIES, equation
from audit_boundary_lengths import dependencies, errors, failed
from check_gain_assembly import measure as replay
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_controls import references
from predict_stitch_program import digest, read, record_json
from score_activated_ease import check_case, cohort_tag, drawing, load_case, sources
from score_stitch_program import reference
from seam_fragments import signature
from select_by_draft import predictions
from trace_generated_assembly import assemble
from verify_boundary_lengths import export, triangulate

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.xpbd import XPBDConfig

GROUPS = ("reader", "procedure", "both")
SIM = ("parent", "mixed", "reference")
STAGES = ("curves", "dxf", "mesh")
CHECK = (
    "present",
    "readable",
    "clean",
    "warnings",
    "eligible",
    "cap",
    "all_other",
    "complete",
    "violations",
    "harmed",
    "repaired",
)
DRAPE = (
    "present",
    "simulated",
    "converged",
    "inside",
    "end_collision",
    "start_collision",
    "large_drop",
    "drop_um",
    "strain95_ppm",
    "seam_mean_um",
)


def counts(lines, ops, j, m, truth, key, baseline):
    ref = truth.get(key)
    eligible = ref is not None and ref[0] == "ease"
    bad = failed(errors(lines, list(truth.values())))
    target = list(truth).index(key)
    hit = 0
    if eligible and (m not in POLICIES or tuple(ops[j][1]) == tuple(ref[1])):
        hit = int(errors(lines, equation([ref], 0))[0] <= 3)
    other = int(not (bad - {target}))
    return {
        "eligible": int(eligible),
        "cap": hit,
        "all_other": other,
        "complete": hit * other,
        "violations": len(bad),
        "harmed": len(bad - baseline),
        "repaired": len(baseline - bad),
    }


def transfer(folder, case, edit, m, prior):
    p, programs, j, truth, key, n = case
    if not n == len(truth) == len(p.stitches):
        raise ValueError("Gain without complete transfer")
    q, ops = drawing(p, programs, j, m, edit)
    result = {stage: dict.fromkeys(CHECK, 0) for stage in STAGES}
    audit = {}
    if q is None:
        return result, {"status": edit["steps"][m]["status"]}
    analytic = {
        (a, i): e.length()
        for a, panel in q.panels.items()
        for i, e in enumerate(panel.edges)
    }
    baseline = failed(errors(analytic, list(truth.values())))
    for stage, row in result.items():
        row["present"] = 1
        try:
            if stage == "curves":
                lines, issues, warnings = analytic, [], 0
            elif stage == "dxf":
                lines, issues, warnings = export(q, ops, folder / "pattern.dxf")
            else:
                lines, issues, warnings = triangulate(q, 25)
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            if stage == "curves":
                raise
            audit[stage] = {"error": str(exc)}
            continue
        if set(lines) != set(analytic):
            raise ValueError("Changed exported edges")
        v = counts(lines, ops, j, m, truth, key, baseline)
        if stage == "curves" and (
            v["cap"] != prior["reached"]
            or v["complete"] * (1 - prior["cut_failure"]) != prior["whole"]
        ):
            raise ValueError("Independent replay differed")
        row.update(readable=1, clean=int(not issues), warnings=warnings, **v)
        audit[stage] = {
            "issues": [str(i) for i in issues],
            "residuals": errors(lines, list(truth.values())),
        }
    return result, audit


def simulate_one(folder, q, body, cfg):
    row = dict.fromkeys(DRAPE, 0)
    if q is None:
        return row, {"status": "absent"}
    row["present"] = 1
    a = folder / "audit.json"
    if not a.exists():
        try:
            z = assemble(q, body, cfg, 25, folder / "pattern.npz")
            audit = {"xpbd": z}
        except (ArithmeticError, ValueError, RuntimeError) as exc:
            audit = {"error": str(exc)}
        record_json(a, json.loads(compact(audit)))
    audit = read(a)
    if "xpbd" not in audit:
        return row, audit
    z = audit["xpbd"]
    if z["frames_simulated"] != 240 or z["stopped_by"] != "frame_cap":
        return row, {"status": "incomplete"}
    stats = replay(folder, q, body, cfg)
    row.update(
        simulated=1,
        converged=stats["converged"],
        inside=stats["inside"],
        end_collision=int(stats["f239_remote"] > 0),
        start_collision=int(stats["start_remote"] > 0),
        large_drop=int(stats["drop_um"] > 1000000),
        drop_um=stats["drop_um"],
        strain95_ppm=stats["strain95_ppm"],
        seam_mean_um=stats["seam_mean_um"],
    )
    return row, stats


def summarize(rows, xpbd):
    out = []
    if xpbd:
        for m in SIM:
            g = [r["summary"][m] for r in rows]
            out.append(
                dict(
                    support="all",
                    method=m,
                    n=len(g),
                    **{k: sum(v[k] for v in g) for k in DRAPE},
                )
            )
    else:
        for m in MODES:
            for stage in STAGES:
                g = [r["summary"][m][stage] for r in rows]
                out.append(
                    dict(
                        support="all",
                        method=m,
                        axis=stage,
                        n=len(g),
                        **{k: sum(v[k] for v in g) for k in CHECK},
                    )
                )
    return out


def run(validation, refs, lookup, head, first, xpbd):
    part = "first" if first else "all"
    out = head / ("edit_xpbd" if xpbd else "edit_export")
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Home only")
    old = head / "edit_grade"
    proof, files = sources(head, lookup, refs)
    gm, gf = inputs(old, "all", "score_activated_ease")
    if gm["inputs"] != proof:
        raise ValueError("Mixed edit outcomes")
    gains = {}
    unique = {}
    for i in range(113, 501):
        tag = checked(old, gf, i)["group"]
        if tag != "none":
            gains[i] = tag
            unique.setdefault(tag, i)
    if len(gains) != 9 or set(unique) != set(GROUPS):
        raise ValueError("Unexpected set of gains")
    ids = sorted(unique.values()) if xpbd else list(gains)
    cfg = XPBDConfig.from_yaml(
        "configs/xpbd_default.yaml",
        backend="warp",
        device="cpu",
        frame_cap=240,
        stop_at_static=False,
        time_cap_s=300.0,
    )
    dep = dependencies()
    mod = dep["modules"]
    for k in (
        "pipeline/xpbd",
        "pipeline/xpbd_warp",
        "pipeline/body",
        "pipeline/place",
        "compile/dxf",
    ):
        mod[k] = digest(Path("sewable") / (k + ".py"))
    out.mkdir(exist_ok=True)
    protocol = {
        "code": digest(Path(__file__)),
        "grade": digest(old / "all/done.json"),
        "indices": ids,
        "modules": mod,
        "config": cfg.to_dict(),
        "xpbd": xpbd,
        "packages": {k: version(k) for k in ("warp-lang", "triangle", "ezdxf")},
        "helpers": {
            **dep["helpers"],
            **signature(
                (
                    "audit_boundary_lengths",
                    "verify_boundary_lengths",
                    "score_activated_ease",
                    "activate_draft_ease",
                    "check_gain_assembly",
                    "trace_generated_assembly",
                    "diagnose_assembly_stages",
                    "select_by_draft",
                    "paired_controls",
                )
            ),
        },
    }
    record_json(out / "protocol.json", json.loads(compact(protocol)))
    h = digest(out / "protocol.json")
    data, text = predictions(validation)
    cases = [data["cases"][i - 1] for i in (ids[:1] if first else ids)]
    truth = references(cases, "val", refs)
    body = procedural_body() if xpbd else None
    saved = {}
    rows = []
    if not first:
        pilot = inputs(out, "first", "trace_draft_ease")[1]
        if any(digest(out / k) != v for k, v in pilot.items()):
            raise ValueError("Changed pilot")
    for case in cases:
        i = case["rank"]
        name = f"case_{i:03d}.json"
        base = checked(old, gf, i)
        x = load_case(files, i)
        ref = reference(truth[case["garment_id"]])
        src = check_case(
            text["geometry"][i - 1], x["project"], x["edit"], ref, x["old"]
        )
        if src is None or base["group"] != cohort_tag(x["mix"]["results"]):
            raise ValueError("Changed group")
        summary = {}
        audits = {}
        for m in SIM if xpbd else MODES:
            folder = out / name[:-5] / m
            folder.mkdir(parents=True, exist_ok=True)
            receipt = folder / "receipt.json"
            if not receipt.exists():
                if xpbd:
                    q = (
                        ref[0]
                        if m == "reference"
                        else drawing(src[0], src[1], src[2], m, x["edit"])[0]
                    )
                    fields, audit = simulate_one(folder, q, body, cfg)
                else:
                    fields, audit = transfer(
                        folder, src, x["edit"], m, base["results"][m]
                    )
                assets = {p.name: digest(p) for p in folder.iterdir() if p.is_file()}
                value = {
                    "source": h,
                    "input": gf[name],
                    "mode": m,
                    "fields": fields,
                    "audit": audit,
                    "files": assets,
                }
                record_json(receipt, json.loads(compact(value)))
            entry = read(receipt)
            if (
                entry["source"] != h
                or entry["input"] != gf[name]
                or entry["mode"] != m
                or any(digest(folder / k) != v for k, v in entry["files"].items())
            ):
                raise ValueError("Stale trace")
            for file in (receipt, *[folder / k for k in entry["files"]]):
                saved[file.relative_to(out).as_posix()] = digest(file)
            summary[m] = entry["fields"]
            audits[m] = digest(receipt)
            print("checked", len(rows) + 1, m, flush=True)
        row = {
            "rank": i,
            "source": h,
            "input": gf[name],
            "summary": summary,
            "receipts": audits,
        }
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    finish(out, part, saved, {"scores.csv": summarize(rows, xpbd)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "refs", "lookup", "head"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--xpbd", action="store_true")
    run(**vars(p.parse_args()))
