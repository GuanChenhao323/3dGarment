"""Trace edits, DXF and XPBD from the frozen verified gather subset with matched controls."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from assemble_image_edits import verify
from audit_boundary_lengths import archive_data, dependencies, errors, failed, lengths
from control_image_edits import physical
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from score_stitch_program import reference
from seam_fragments import signature
from solve_boundary_guard import STAGES
from summarize_visual_mates import write
from trace_generated_assembly import assemble, edit
from verify_boundary_lengths import export

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.xpbd import XPBDConfig

MODES = ("unchanged", "predicted", "measured")
PHYSICAL = ("reference", "raw", "equal_count", "unchanged", "predicted", "measured")


def variants(p, ops):
    j = next(i for i, t in enumerate(ops) if t[0] == "gather")
    a, b = [p.edge(tuple(e)).length() for e in ops[j][1:3]]
    entries = {"unchanged": (p, ops, None)}
    for mode in ("predicted", "measured"):
        rules = list(ops)
        if mode == "measured":
            rules[j] = [*rules[j][:3], a / b]
        q, after, report = edit(p, rules)
        if report["target"] != j or report["max_l1_mm"] > 10.00001:
            raise ValueError("Wrong edit")
        entries[mode] = (q, after, report)
    return ops[j], entries


def update(truth, target):
    matches = [
        i
        for i, t in enumerate(truth)
        if t[0] == "gather"
        and tuple(t[1]) == tuple(target[1])
        and tuple(t[2]) == tuple(target[2])
    ]
    if len(matches) != 1:
        return None, truth
    i = matches[0]
    expected = list(truth)
    expected[i] = [*truth[i][:3], 1.05 * truth[i][3]]
    return i, expected


def examine(entries, target, truth, out):
    i, expected = update(truth, target)
    rows = {}
    for mode, (q, ops, report) in entries.items():
        v = lengths(q)
        result = {
            "target_match": int(i is not None),
            "modal": int(i is not None and abs(truth[i][3] - 1.1) < 1e-7),
            "clean": int(not failures(q)),
            "export_ok": 0,
        }
        try:
            with TemporaryDirectory(dir=out) as folder:
                lines, issues, _ = export(q, ops, Path(folder) / "edit.dxf")
            if (
                lines.keys() != v["metric"].keys()
                or max(abs(x - v["metric"][k]) for k, x in lines.items()) > 1e-6
            ):
                raise AssertionError("DXF mismatch")
            result["export_ok"] = int(not issues)
            v["metric"] = lines
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            result["failure"] = str(exc)
        bad = {k: failed(errors(v[k], expected)) for k in STAGES}
        union = set.union(*bad.values())
        result["target_pass"] = int(i is not None and i not in bad["analytic"])
        result["target_all"] = int(
            i is not None and i not in union and result["export_ok"]
        )
        result["analytic_all"] = int(
            i is not None and not bad["analytic"] and result["clean"]
        )
        result["all_formats"] = int(
            i is not None and not union and result["clean"] and result["export_ok"]
        )
        result["other_bad"] = len(bad["analytic"] - {i})
        result["notes"] = report
        result["bad"] = {k: sorted(x) for k, x in bad.items()}
        rows[mode] = result
    return rows


def drape(path, p, body, cfg, stamp):
    path.mkdir(exist_ok=True, parents=True)
    archive = path / "pattern.npz"
    dest = path / "result.json"
    if not dest.exists():
        result = {"source": stamp, "dxf_pass": None, "edit_pass": None}
        try:
            result["xpbd"] = assemble(p, body, cfg, 25.0, archive)
            result["hits"] = verify(p, archive, cfg)
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            result["error"] = str(exc)
        record_json(dest, json.loads(compact(result)))
    r = read(dest)
    if r["source"] != stamp or ("xpbd" in r and digest(archive) != r["xpbd"]["sha256"]):
        raise ValueError("Changed simulation")
    return r


def run(
    paired,
    refs,
    pred,
    rules,
    base,
    archive,
    draw,
    solutions,
    grade,
    actual,
    out,
    action,
):
    from score_coupled_images import cohort

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    load = archive_data(pred, rules, base, archive, draw, solutions, grade)
    meta = read(actual / "protocol.json")
    seal = actual / "verified/done.json"
    if (
        meta["source"] != digest(grade / "all/done.json")
        or read(seal)["source"] != digest(actual / "protocol.json")
        or meta["code"]
        != digest(Path(__file__).with_name("verify_boundary_lengths.py"))
        or read(pred / "sealed.json")["paired"] != digest(paired / "paired.json")
        or read(archive / "protocol.json")["refs"] != digest(refs)
    ):
        raise ValueError("Unpaired inputs")
    ranks = []
    for i in meta["selected"]:
        name = f"case_{i:03d}.json"
        if digest(draw / name) != read(draw / "done.json")["files"][name]:
            raise ValueError("Wrong selection")
        if read(draw / name)["choices"]:
            ranks.append(i)
    if len(ranks) != 17:
        raise ValueError("Unexpected support")
    cfg = XPBDConfig.from_yaml(
        "configs/xpbd_default.yaml",
        backend="warp",
        device="cpu",
        frame_cap=240,
        stop_at_static=False,
        time_cap_s=300.0,
    )
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        json.loads(
            compact(
                {
                    "code": digest(Path(__file__)),
                    "source": digest(seal),
                    "ranks": ranks,
                    "config": cfg.to_dict(),
                    "refs": digest(refs),
                    "scripts": signature(
                        (
                            "trace_generated_assembly",
                            "assemble_image_edits",
                            "control_image_edits",
                            "solve_local_seam_graph",
                            "audit_boundary_lengths",
                            "verify_boundary_lengths",
                        )
                    ),
                    "simulator": {
                        k: digest(Path("sewable/pipeline") / (k + ".py"))
                        for k in ("xpbd", "xpbd_warp", "mesh", "place", "body")
                    },
                    **dependencies(),
                }
            )
        ),
    )
    stamp = digest(out / "protocol.json")
    if action == "edits":
        rows = []
        for i in ranks:
            s, truth, arms = load(i)
            if not s["median_count"]["verified"]:
                raise ValueError("Lost original")
            p, ops, _ = arms["median_count"]
            target, entries = variants(p, ops)
            path = out / f"edit_{i:03d}.json"
            if not path.exists():
                record_json(
                    path,
                    json.loads(
                        compact(
                            {
                                "source": stamp,
                                "rank": i,
                                "results": examine(entries, target, truth, out),
                            }
                        )
                    ),
                )
            saved = read(path)
            if saved["source"] != stamp or saved["rank"] != i:
                raise ValueError("Stale edit")
            rows.append(saved["results"])
            print("edited", len(rows), flush=True)
        keys = (
            "target_match",
            "modal",
            "clean",
            "export_ok",
            "target_pass",
            "target_all",
            "analytic_all",
            "all_formats",
            "other_bad",
        )
        write(
            out / "edits.csv",
            [
                dict(
                    method=m,
                    n=len(rows),
                    **{k: sum(r[m][k] for r in rows) for k in keys},
                )
                for m in MODES
            ],
        )
    else:
        cases = cohort(paired, refs)
        body = procedural_body()
        results = []
        for k, i in enumerate((ranks[0], ranks[-1]), 1):
            _, _, arms = load(i)
            _, entries = variants(*arms["median_count"][:2])
            shapes = {
                "reference": reference(cases[i - 1])[0],
                "raw": arms["raw"][0],
                "equal_count": arms["equal_count"][0],
                **{m: v[0] for m, v in entries.items()},
            }
            for m in PHYSICAL:
                folder = out / f"{i:03d}_{m}"
                r = drape(folder, shapes[m], body, cfg, stamp)
                row = physical(k, m, folder, r)
                results.append(row)
                print(
                    k,
                    m,
                    row["failed"],
                    row["frames"],
                    row["converged"],
                    row["nonlocal_final"],
                    flush=True,
                )
                if action == "pilot":
                    return
        write(out / "assembly.csv", results)
    print("complete", action, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "pred",
        "rules",
        "base",
        "archive",
        "draw",
        "solutions",
        "grade",
        "actual",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("action", choices=("edits", "pilot", "assembly"))
    run(**vars(ap.parse_args()))
