"""Trace the deployed shape/solver choice and candidate coverage on the same native drape cohort."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from evaluate_visual_repair_selection import checks, passes
from export_repair_spec import native_edges
from panel_shape_prior import load_models, proposal
from prepare_localized_drape_cohort import link
from prepare_recovered_drapes import record_json
from route_shape_prior_repairs import choose_inputs
from score_drape_cohort import paired
from trace_sparse_repairs import by_id

from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import schema_violations, text_to_pattern


def roster(study):
    ids = (study / "ids.txt").read_text().splitlines()
    manifest = json.loads((study / "selection.json").read_text())
    if len(set(ids)) != 36 or ids != [x["id"] for x in manifest["cases"]]:
        raise ValueError("Expected the original 36-design roster")
    return ids


def copy_result(studies, gid, signature, config, meta, destination):
    sid = gid.split("__")[-1]
    output = destination / "simulations" / sid / "direct" / "result.json"
    if output.exists():
        result = json.loads(output.read_text())
        p = result["protocol"]
        if (p["id"], p["arm"], p["spec_sha256"], p["config_sha256"]) != (
            gid,
            "direct",
            signature,
            config,
        ) or result.get("export") != meta:
            raise ValueError("Existing direct drape has incompatible inputs")
        return
    for study in studies:
        for arm in ("native", "raw", "model", "length"):
            src = study / "simulations" / sid / arm / "result.json"
            if not src.exists():
                continue
            result = json.loads(src.read_text())
            p = result["protocol"]
            if (p["id"], p["arm"], p["config_sha256"]) != (gid, arm, config):
                raise ValueError("Incompatible simulation inputs")
            if p["spec_sha256"] != signature:
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            result.pop("same_geometry_as", None)
            result.update(
                protocol={**p, "arm": "direct"},
                export=meta,
                reused_study=study.name,
                reused_original_arm=arm,
            )
            record_json(output, result)
            return


def prepare(a):
    ids = roster(a.bounded)
    records, preds = by_id(a.records, 500), by_id(a.predictions)
    lookup = load_models(a.prior)["conditional"]
    cfg = hashlib.sha256(a.config.read_bytes()).hexdigest()
    a.out.mkdir(parents=True, exist_ok=True)
    for name in ("ids.txt", "selection.json"):
        link(a.bounded / name, a.out / name)
    choices = []
    for gid in ids:
        batch, body, sid = gid.split("__")
        key = gid + ":geo2con"
        filename = sid + "_specification.json"
        geom = records[key]["geometry_text"]
        geometry = json.loads(geom)
        # Satisfy the decoder's per-stitch declaration requirement. The proposal uses only panel vertices.
        neutral = [["seam_equal", s[0], s[1]] for s in geometry["stitches"]]
        raw, _, issues = text_to_pattern(
            json.dumps({"constraints": neutral, "quantities": []}), geometry_text=geom
        )
        if schema_violations(issues):
            raise ValueError("Cannot decode geometry-only input")
        candidate, stats = proposal(raw, geometry, lookup)
        dest = a.out / sid / "direct"
        dest.mkdir(parents=True, exist_ok=True)
        if stats["moved_vertices"]:
            native = json.loads((a.dataset / batch / body / sid / filename).read_text())
            spec, err = native_edges(native, candidate)
            record_json(dest / filename, spec)
        else:
            link(a.bounded / sid / "raw" / filename, dest / filename)
            err = 0.0
        meta = {
            "id": gid,
            "method": "direct",
            "decision": "conditional_shape",
            "roundtrip_max_mm": err,
            **stats,
        }
        record_json(dest / "export.json", meta)
        case = {"id": gid, "rules": {}}
        for rule in ("model", "length"):
            raw_ok, shape_ok = choose_inputs(records[key], preds[key], lookup, rule)
            archive = json.loads((a.solved / sid / rule / "export.json").read_text())
            if (
                archive["id"] != gid
                or archive["method"] != rule
                or archive["decision"] not in ("raw", "localized")
            ):
                raise ValueError("Expected matched shape-targeted solver export")
            feasible = archive["decision"] != "raw"
            selected = (
                "direct"
                if shape_ok
                else "raw"
                if raw_ok
                else rule
                if feasible
                else "direct"
            )
            case["rules"][rule] = {
                "choice": selected,
                "shape_ok": shape_ok,
                "raw_ok": raw_ok,
                "solver_feasible": feasible,
            }
        choices.append(case)
        sig = hashlib.sha256((dest / filename).read_bytes()).hexdigest()
        copy_result([a.bounded, *a.reuse], gid, sig, cfg, meta, a.out)
    record_json(a.out / "choices.json", choices)


def endpoint(row, name):
    c = row["candidates"][name]
    orig = row["candidates"]["raw"]["surface_mm"]
    return (
        c["program_pass"]
        and c["surface_mm"] is not None
        and orig is not None
        and c["surface_mm"] <= orig + 1e-6
    )


def summarize(rows):
    policies = {}
    for name in (
        "raw",
        "solved_model",
        "solved_length",
        "direct",
        "routed_model",
        "routed_length",
    ):
        selected = [r["choices"].get(name, name) for r in rows]
        data = [r["candidates"][k] for r, k in zip(rows, selected, strict=True)]
        matches = [
            (c["surface_mm"], r["candidates"]["raw"]["surface_mm"])
            for c, r in zip(data, rows, strict=True)
            if c["surface_mm"] is not None
            and r["candidates"]["raw"]["surface_mm"] is not None
        ]
        policies[name] = {
            "total": len(rows),
            "program_pass": sum(c["program_pass"] for c in data),
            "surface_evaluable": sum(c["surface_mm"] is not None for c in data),
            "joint": sum(endpoint(r, k) for r, k in zip(rows, selected, strict=True)),
            "surface_vs_raw": paired([x for x, _ in matches], [y for _, y in matches]),
        }
    old = ("raw", "bounded", "length", "uniform", "calibrated")
    counts = {}
    menus = {
        "original": old,
        "plus_solvers": (*old, "solved_model", "solved_length"),
        "all": (*old, "solved_model", "solved_length", "direct"),
    }
    for name, menu in menus.items():
        available = [any(endpoint(r, k) for k in menu) for r in rows]
        counts[name] = {
            "program_pass_available": sum(
                any(r["candidates"][k]["program_pass"] for k in menu) for r in rows
            ),
            "joint_available": sum(available),
            "newly_joint_vs_original": [
                r["id"]
                for r, ok in zip(rows, available, strict=True)
                if ok and not any(endpoint(r, k) for k in old)
            ],
        }
    model = [endpoint(r, r["choices"]["routed_model"]) for r in rows]
    length = [endpoint(r, r["choices"]["routed_length"]) for r in rows]
    delta = np.asarray(model, dtype=int) - np.asarray(length, dtype=int)
    draw = np.random.default_rng(0).choice(delta, (5000, len(rows)), replace=True)
    return {
        "policies": policies,
        "candidate_coverage": counts,
        "routed_joint_model_vs_length": {
            "n": len(rows),
            "only_model": int(np.sum(delta > 0)),
            "only_length": int(np.sum(delta < 0)),
            "fraction_difference": float(delta.mean()),
            "paired_ci95": np.percentile(draw.mean(axis=1), [2.5, 97.5]).tolist(),
        },
    }


def score(a):
    ids = roster(a.direct)
    old = json.loads(a.previous.read_text())["cases"]
    selected = json.loads((a.direct / "choices.json").read_text())
    strict = json.loads((a.solved / "metrics.json").read_text())["cases"]
    if any([r["id"] for r in data] != ids for data in (old, selected, strict)):
        raise ValueError("Unpaired candidate studies")
    records, preds = by_id(a.records, 500), by_id(a.predictions)
    routed = {
        rule: by_id_from_policy(path)
        for rule, path in (("model", a.model_policy), ("length", a.length_policy))
    }
    rows = []
    for i, gid in enumerate(ids):
        sid = gid.split("__")[-1]
        key = gid + ":geo2con"
        row = records[key]
        decisions = checks(a.solved, row, preds[key])
        cand = {
            k: {"surface_mm": v["surface_mm"], "program_pass": v["program_pass"]}
            for k, v in old[i].items()
            if k != "id"
        }
        result = json.loads(
            (a.direct / "simulations" / sid / "direct" / "result.json").read_text()
        )
        if (result["protocol"]["id"], result["protocol"]["arm"]) != (gid, "direct"):
            raise ValueError("Wrong direct drape")
        surface = None
        if not result.get("failure"):
            d = result["distance"]
            surface = float(
                np.mean(
                    [
                        d[k]["mean_mm"]
                        for k in ("candidate_to_reference", "reference_to_candidate")
                    ]
                )
            )
        _, oracle, issues = text_to_pattern(
            row["messages"][-1]["content"][0]["text"],
            geometry_text=row["geometry_text"],
        )
        if schema_violations(issues):
            raise ValueError("Invalid evaluation declaration")
        p = load_garmentcode(
            a.direct / sid / "direct" / (sid + "_specification.json"), derive_flip=False
        )
        cand["direct"] = {"program_pass": passes(p, oracle), "surface_mm": surface}
        choices = {}
        for rule in ("model", "length"):
            stat = strict[i]["arms"][rule]
            cand["solved_" + rule] = {
                "surface_mm": stat.get("surface_mm"),
                "program_pass": decisions[rule]["program_pass"],
            }
            choice = selected[i]["rules"][rule]["choice"]
            if key in routed[rule]:
                expected = {"raw": "raw", "shape": "direct", "solver": rule}[
                    routed[rule][key]
                ]
                if choice != expected:
                    raise ValueError("Routing differs from the paired 2D evaluation")
            choices["routed_" + rule] = "solved_" + rule if choice == rule else choice
        rows.append({"id": gid, "choices": choices, "candidates": cand})
    record_json(
        a.out,
        {
            "all_36": summarize(rows),
            "post_camera_pilot": summarize(rows[3:]),
            "cases": rows,
        },
    )


def by_id_from_policy(path):
    rows = json.loads(path.read_text())["cases"]
    result = {r["id"]: r["choices"]["shape_raw_then_solver_else_shape"] for r in rows}
    if len(rows) != 488 or len(result) != 488:
        raise ValueError("Expected archived postpilot routing decisions")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    prep, judge = sub.add_parser("prepare"), sub.add_parser("score")
    for parser, keys in [
        (prep, ("bounded", "solved", "dataset", "prior", "config")),
        (judge, ("direct", "previous", "solved", "model-policy", "length-policy")),
    ]:
        for k in (*keys, "records", "predictions", "out"):
            parser.add_argument("--" + k, type=Path, required=True)
    prep.add_argument("--reuse", type=Path, nargs="*", default=[])
    a = ap.parse_args()
    if a.action == "prepare":
        prepare(a)
    else:
        score(a)


if __name__ == "__main__":
    main()
