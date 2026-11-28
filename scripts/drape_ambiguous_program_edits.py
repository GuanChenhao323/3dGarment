"""Drape both admissible fixed-fullness edits and the measured solver answers on one body."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

from calibrate_seam_residuals import training_bands
from compare_drape_surfaces import directed, read_surface
from export_repair_spec import native_edges
from measure_secondary_gather_edit import evaluate, source_variants
from paired_panel_prior import read_pairs
from panel_shape_prior import load_models
from prepare_recovered_drapes import record_json
from run_paired_drape import compute
from trace_sparse_repairs import by_id


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(a):
    rows = []
    if a.eligibility:
        ids = a.roster.read_text().splitlines()
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Invalid replication roster")
        for gid in ids:
            f = a.eligibility / a.cohort / (gid.split("__")[-1] + ".json")
            audit = json.loads(f.read_text())
            if audit["id"] != gid or audit["protocol"] != "canonical-ease-v1":
                raise ValueError("Incorrect source feasibility audit")
            pairs = [p for p in audit["feasible_pairs"] if p["difference_mm"] > 1]
            if pairs:
                best = max(pairs, key=lambda p: p["difference_mm"])
                rows.append(
                    {
                        "id": gid,
                        "cohort": a.cohort,
                        "pair": {
                            "controls": best["controls"],
                            "global_best_difference_mm": best["difference_mm"],
                            "global_best_edge": best["edge"],
                            "ease_bounds": best["ease_bounds"],
                        },
                    }
                )
        return rows
    for group in ("gains9", "reference12"):
        files = sorted((a.fixed / group).glob("rand*.json"))
        if len(files) != {"gains9": 9, "reference12": 12}[group]:
            raise ValueError("Incomplete fixed-fullness cohort")
        for f in files:
            x = json.loads(f.read_text())
            y = json.loads((a.secondary / group / f.name).read_text())
            if y["id"] != x["id"]:
                raise ValueError("Unmatched cohort")
            eligible = {
                s["controls"]
                for s in x["solutions"]
                if s["other_seams_at_5"]["ambiguous_or_changed_type_direction"] == 0
                and s["other_seams_at_5"]["gather_factors_changed_gt_1e-5"] == 0
                and s["partner_response_error_mm"] <= 1
            }
            pairs = [
                p
                for p in y.get("pairwise_observability", [])
                if set(p["controls"]) <= eligible and p["global_best_difference_mm"] > 1
            ]
            if pairs:
                pair = max(pairs, key=lambda p: p["global_best_difference_mm"])
                rows.append({"id": x["id"], "cohort": group, "pair": pair})
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Invalid native pair selection")
    return rows


def prepare(a):
    rows = select(a)
    record_json(a.out / "selection.json", rows)
    if a.with_solver:
        records = [by_id(p, 500) for p in (a.sparse, a.clean, a.predictions)]
        base = load_models(a.prior)["conditional"]
        prior = read_pairs(a.partner_prior)
        bands = training_bands(a.bands, "keyed")
    for row in rows:
        gid = row["id"]
        batch, body, sid = gid.split("__")
        if body != "default_body":
            raise ValueError("Expected shared default body")
        src = a.dataset / batch / body / sid / (sid + "_specification.json")
        native = json.loads(src.read_text())
        case = a.out / sid
        case.mkdir(exist_ok=True)
        x = json.loads((a.fixed / row["cohort"] / (sid + ".json")).read_text())
        variants = source_variants(x, a.dataset)
        alternatives = row["pair"]["controls"]
        arms = {
            label: variants[name][1]
            for label, name in zip(("A", "B"), alternatives, strict=True)
        }
        if a.with_solver:
            qpath = a.queries / (sid + ".json")
            if not qpath.exists() and a.available_only:
                continue
            q = json.loads(qpath.read_text())
            if q["id"] != gid:
                raise ValueError("Different transferred query")
            k = gid + ":geo2con"
            triple = [records[0][k], records[1][k], records[2][k]["text"]]
            patterns = {}
            trial = evaluate(
                x,
                triple,
                base,
                prior,
                bands,
                a.dataset,
                "transferred",
                q["selected_edge"],
                deployed=patterns,
            )
            record_json(case / "edits.json", json.loads(json.dumps(trial)))
            common = patterns["attributed", alternatives[0], False]
            for name in alternatives[1:]:
                if common.to_json() != patterns["attributed", name, False].to_json():
                    raise ValueError("Primary-only edit depends on extra measurement")
            arms["single"] = common
            for label, name in zip(("A", "B"), alternatives, strict=True):
                for m in ("attributed", "length"):
                    arms[m + "_" + label] = patterns[m, name, True]
        for arm, p in arms.items():
            folder = case / arm
            folder.mkdir(exist_ok=True)
            spec, err = native_edges(native, p)
            if err > 1e-5:
                raise ValueError("Edited source outline did not round-trip")
            record_json(folder / src.name, spec)
            record_json(
                folder / "export.json",
                {
                    "id": gid,
                    "arm": arm,
                    "source_sha256": digest(src),
                    "roundtrip_max_mm": err,
                    "controls": alternatives,
                    "source_pair_difference_mm": row["pair"][
                        "global_best_difference_mm"
                    ],
                },
            )


def simulate(a):
    if a.baseline_study:
        selection = json.loads((a.baseline_study / "selection.json").read_text())
        record_json(a.out / "selection.json", selection)
        baseline_results = a.baseline_results or a.baseline_study
        if json.loads((baseline_results / "selection.json").read_text()) != selection:
            raise ValueError("Different reference drape cohort")
    rows = json.loads((a.out / "selection.json").read_text())
    for row in rows:
        gid = row["id"]
        batch, body, sid = gid.split("__")
        if body != "default_body":
            raise ValueError("Expected fixed default body")
        case = a.out / sid
        cache = {}
        reference = a.dataset / batch / body / sid / (sid + "_sim.ply")
        for label, arm in (
            ("A1", "A"),
            ("B1", "B"),
            ("B2", "B"),
            ("A2", "A"),
            *(
                (s, s)
                for s in (
                    "single",
                    "attributed_A",
                    "attributed_B",
                    "length_A",
                    "length_B",
                )
            ),
        ):
            folder = case / arm
            baseline = None
            if a.baseline_study:
                source = a.baseline_study / sid
                folder = (
                    source / arm
                    if arm in ("A", "B", "single")
                    else a.field_study / sid / a.field_policy / arm
                )
                baseline = json.loads(
                    (
                        baseline_results / sid / "simulations" / label / "result.json"
                    ).read_text()
                )
            spec = folder / (sid + "_specification.json")
            path = case / "simulations" / label
            path.mkdir(parents=True, exist_ok=True)
            key = digest(spec)
            protocol = {
                "arm": label,
                "id": gid,
                "spec": key,
                "config": digest(a.config),
                "texture": digest(a.texture),
                "body": "mean_all",
            }
            record = path / "result.json"
            if record.exists():
                out = json.loads(record.read_text())
                if out["protocol"] != protocol:
                    raise ValueError("Different saved drape")
            else:
                if baseline and baseline["protocol"] == protocol:
                    out = {
                        **baseline,
                        "reused_baseline": str(baseline_results.resolve()),
                    }
                elif baseline and (
                    arm in ("A", "B", "single")
                    or {k: v for k, v in baseline["protocol"].items() if k != "spec"}
                    != {k: v for k, v in protocol.items() if k != "spec"}
                ):
                    raise ValueError("Baseline references or native settings differ")
                elif arm not in ("A", "B") and key in cache:
                    out = {**cache[key], "same_geometry": cache[key]["protocol"]["arm"]}
                else:
                    out = compute(spec, reference, path, a)
                out["protocol"] = protocol
                record_json(record, out)
            if arm not in ("A", "B"):
                cache[key] = out
            print(sid, label, out.get("failure", "ok"), flush=True)


def score(a):
    rows = json.loads((a.out / "selection.json").read_text())
    scores = []
    for row in rows:
        sid = row["id"].split("__")[-1]
        case = a.out / sid
        surfaces = {}
        quality = {}
        sourcepaths = []
        arms = (
            "A1",
            "A2",
            "B1",
            "B2",
            "single",
            "attributed_A",
            "attributed_B",
            "length_A",
            "length_B",
        )
        for arm in arms:
            r = json.loads((case / "simulations" / arm / "result.json").read_text())
            if r["protocol"]["arm"] != arm or r["protocol"]["id"] != row["id"]:
                raise ValueError("Wrong simulation")
            d = r.get("drape", {})
            quality[arm] = {
                k: d.get(k) for k in ("static", "self_collisions", "body_collisions")
            }
            if r.get("failure"):
                quality[arm]["failure"] = r["failure"]
                continue
            mesh = Path(d["final_mesh"]).resolve()
            if arm in arms[:4]:
                if mesh in sourcepaths:
                    raise ValueError("Source repeats reuse the same drape")
                sourcepaths.append(mesh)
            surfaces[arm] = read_surface(mesh, 10)
        distances = {}

        def distance(a, b, distances=distances, surfaces=surfaces):
            key = "|".join(sorted((a, b)))
            if key not in distances:
                first, last = sorted((a, b))
                u, v = surfaces[first], surfaces[last]
                # Same sampling seed for each direction makes the estimator symmetric in its inputs.
                distances[key] = (
                    directed(u, v, 20000, 0)["mean_mm"]
                    + directed(v, u, 20000, 0)["mean_mm"]
                ) / 2
            return distances[key]

        within = [
            distance(i, j)
            for i, j in (("A1", "A2"), ("B1", "B2"))
            if i in surfaces and j in surfaces
        ]
        between = [
            distance(i, j)
            for i, j in product(("A1", "A2"), ("B1", "B2"))
            if i in surfaces and j in surfaces
        ]
        armscores = {}
        for label in ("A", "B"):
            opposite = "B" if label == "A" else "A"
            for method in ("single", "attributed", "length"):
                key = method if method == "single" else method + "_" + label
                if key not in surfaces or len(sourcepaths) != 4:
                    continue
                armscores[key + "->" + label] = {
                    "correct_references": [
                        distance(key, label + str(i)) for i in (1, 2)
                    ],
                    "alternate_references": [
                        distance(key, opposite + str(i)) for i in (1, 2)
                    ],
                }
        scores.append(
            {
                "id": row["id"],
                "quality": quality,
                "within": within,
                "between": between,
                "all_between_exceed_within": min(between) > max(within)
                if len(between) == 4 and len(within) == 2
                else None,
                "targets": armscores,
            }
        )
    record_json(a.out / "scores.json", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "simulate", "score"))
    for k in (
        "out",
        "fixed",
        "secondary",
        "dataset",
        "sparse",
        "clean",
        "predictions",
        "prior",
        "partner-prior",
        "bands",
        "queries",
        "config",
        "texture",
        "system-dir",
    ):
        p.add_argument("--" + k, type=Path, required=k == "out")
    p.add_argument("--with-solver", action="store_true")
    p.add_argument("--available-only", action="store_true")
    p.add_argument("--eligibility", type=Path)
    p.add_argument("--roster", type=Path)
    p.add_argument("--cohort")
    p.add_argument("--baseline-study", type=Path)
    p.add_argument("--baseline-results", type=Path)
    p.add_argument("--field-study", type=Path)
    p.add_argument(
        "--field-policy",
        default="transfer_ease",
        choices=(
            "static_fixed",
            "static_ease",
            "transfer_fixed",
            "transfer_ease",
            "joint_response_ease",
            "anchored_secondary_ease",
            "regular_only_ease",
        ),
    )
    a = p.parse_args()
    if bool(a.baseline_study) != bool(a.field_study):
        p.error("Supply both baseline and transferred geometry studies")
    if a.baseline_results and not a.baseline_study:
        p.error("--baseline-results requires a baseline study")
    if len({bool(a.eligibility), bool(a.roster), bool(a.cohort)}) != 1:
        p.error("Supply a feasibility study, its cohort name and roster together")
    a.out.mkdir(parents=True, exist_ok=True)
    {"prepare": prepare, "simulate": simulate, "score": score}[a.action](a)
