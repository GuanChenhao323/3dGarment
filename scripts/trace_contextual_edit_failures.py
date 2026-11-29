"""Edit the short side on every proposed ease-to-gather substitution, holding repair fixed."""

import argparse
import json
from pathlib import Path

from calibrate_seam_residuals import training_bands
from compare_visible_repairs import full_prediction, pair
from condition_gather_edit import dimension
from export_repair_spec import native_edges
from measure_secondary_gather_edit import applied, decode
from native_stitch_indices import load_indexed_native
from paired_panel_prior import lookup, read_pairs
from panel_shape_prior import load_models
from prepare_recovered_drapes import record_json
from repair_with_seam_evidence import repair
from trace_sparse_repairs import by_id

from sewable.check import check_pattern
from sewable.gen.train import target_of


def state(p, oracle, short, long):
    report = check_pattern(p, oracle).to_json()
    errors = [
        x
        for x in report["items"]
        if x["level"] in ("T0", "T1", "T2") and x["status"] == "fail"
    ]
    own = [
        x
        for x in errors
        if x["check"] in ("seam_length", "gather_ratio", "ease_ratio")
        and pair(*zip(x["ids"]["panels"], x["ids"]["edges"], strict=True))
        == pair(short, long)
    ]
    return {
        "short_mm": p.edge(short).length(),
        "long_mm": p.edge(long).length(),
        "program_errors": len(errors),
        "requested_seam_errors": own,
    }


def run(a):
    inputs, clean, original = [by_id(p, 500) for p in (a.view, a.clean, a.predictions)]
    base, partners = load_models(a.prior)["conditional"], read_pairs(a.pairs)
    bands = training_bands(a.bands, "keyed")
    confirmed = json.loads(a.corroborated.read_text())["changes"]
    output, selected = [], []
    changes = json.loads(a.proposals.read_text())["changes"]
    if a.one_seam_per_garment:
        changes.sort(key=lambda c: (c["id"], pair(*c["edges"])))
    for change in changes:
        gid = change["id"]
        row, raw = inputs[gid], original[gid]["text"]
        geom = row["geometry_text"]
        obj = json.loads(geom)
        truth = target_of(row)
        if truth != target_of(clean[gid]):
            raise ValueError("Paired program references differ")
        _, oracle = decode(truth, geom)
        native, _ = decode(truth, clean[gid]["geometry_text"])
        model, _ = lookup(obj, base, partners, "attributed")
        start, repair_info = repair(geom, raw, "model", model, bands)
        long, short = map(tuple, change["after"][1:3])
        graph = json.loads(raw)
        if a.ablate_target:
            # Keep the generated repair and every other edit declaration fixed.
            (slot,) = [
                i
                for i, c in enumerate(graph["constraints"])
                if c[0] in ("seam_equal", "ease", "gather")
                and pair(*c[1:3]) == pair(long, short)
            ]
            generated = graph["constraints"][slot]
            graph["constraints"][slot] = change["before"]
            original_edit = json.dumps(graph)
        else:
            (slot,) = [
                i for i, c in enumerate(graph["constraints"]) if c == change["before"]
            ]
            original_edit = raw
        graph["constraints"][slot] = change["after"]
        result = {
            "id": gid,
            "intervention": change,
            "corroborated": change in confirmed,
            "clean": state(native, oracle, short, long),
            "start": state(start, oracle, short, long),
            "repair": repair_info["choice"],
            "variants": {},
        }
        patterns = {}
        arms = [("original", original_edit), ("promotion", json.dumps(graph))]
        if a.ablate_target:
            result["generated_relation"] = generated
            arms.append(("generator", raw))
        if a.diagnose:
            arms.append(("program_on_repair", truth))
        if a.export or a.diagnose:
            arms.append(("reference", truth))
        for name, text in arms:
            trial = {}
            for delta in (0, 5):
                if name == "reference":
                    seed, g = decode(text, clean[gid]["geometry_text"])
                elif name == "program_on_repair":
                    _, g = decode(text, geom)
                    seed = start
                else:
                    _, g = decode(
                        json.dumps(full_prediction(text, obj["stitches"], "model")),
                        geom,
                    )
                    seed = start
                target = start.edge(short).length() + delta
                p, meta = applied(
                    seed,
                    g,
                    oracle,
                    dimension("observed_short_dimension", short, target),
                    None,
                    diagnose=a.diagnose,
                )
                trial[str(delta)] = {
                    **state(p, oracle, short, long),
                    "accepted": meta["accepted"],
                    **(
                        {
                            k: meta[k]
                            for k in (
                                "solver_reason",
                                "exceeded_move_budget",
                                "unsolvable",
                            )
                        }
                        if a.diagnose
                        else {}
                    ),
                    "budget_mm": meta["budget_mm"],
                    "dimension_error_mm": p.edge(short).length() - target,
                }
                patterns[name, delta] = p
            result["variants"][name] = trial
        if a.export and all(
            x["accepted"]
            and abs(x["dimension_error_mm"]) <= 0.1
            and (method != "reference" or x["program_errors"] == 0)
            for method, trials in result["variants"].items()
            for x in trials.values()
        ):
            stable = gid.split(":")[0]
            if stable in selected:
                if a.one_seam_per_garment:
                    result["export"] = (
                        "another accepted seam was selected in canonical edge order"
                    )
                    output.append(result)
                    continue
                raise ValueError("Multiple selected seam requests on one garment")
            selected.append(stable)
            batch, body, sid = stable.split("__")
            file = sid + "_specification.json"
            spec = json.loads((a.dataset / batch / body / sid / file).read_text())
            _, indexed = load_indexed_native(spec)
            (index,) = [i for i, s in indexed.items() if {s.a, s.b} == {short, long}]
            for (method, delta), p in patterns.items():
                document, error = native_edges(spec, p)
                if error > 1e-5:
                    raise ValueError("Outline did not round-trip")
                dest = a.export / sid / (method + "_" + str(delta))
                dest.mkdir(parents=True, exist_ok=True)
                record_json(dest / file, document)
                record_json(
                    dest / "export.json",
                    {
                        "id": stable,
                        "method": method,
                        "delta_mm": delta,
                        "stitch": index,
                        "short": list(short),
                        "long": list(long),
                        "roundtrip_max_mm": error,
                        "input_short_mm": start.edge(short).length(),
                    },
                )
        output.append(result)
    record_json(a.out, output)
    if a.export:
        a.export.mkdir(parents=True, exist_ok=True)
        roster = a.export / "ids.txt"
        ids = "".join(g + "\n" for g in selected)
        if roster.exists() and roster.read_text() != ids:
            raise ValueError("Candidate simulation roster changed")
        if not roster.exists():
            roster.write_text(ids)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "view",
        "clean",
        "predictions",
        "prior",
        "pairs",
        "bands",
        "proposals",
        "corroborated",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--export", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument(
        "--diagnose",
        action="store_true",
        help="Compare the same absolute request with program labels on the repaired and clean outlines and record solver rejection reasons.",
    )
    p.add_argument(
        "--one-seam-per-garment",
        action="store_true",
        help="Export the first eligible seam in canonical order and score every request in 2D.",
    )
    p.add_argument(
        "--ablate-target",
        action="store_true",
        help="Replace only the target edit relation by its geometric or transferred prediction; also evaluate the unmodified generator.",
    )
    args = p.parse_args()
    if bool(args.export) != bool(args.dataset):
        p.error("Supply native dataset and export directory together")
    run(args)
