"""Score the prospectively selected clean/sparse twins under a fixed final adapter and repair policy."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from calibrate_seam_residuals import training_bands
from evaluate_paired_repair_evidence import effects
from panel_shape_prior import load_models
from repair_with_seam_evidence import repair
from score_repair_geometry import samples, score
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern

VIEWS = ("clean", "sparse")
COMPARATORS = ("ungated", "length", "equal")
PRIMARY = "clean_unchanged_and_sparse_checked_improved"
NEW_FAILURE = "new_failure_repaired_and_clean_preserved"


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def measure_pair(records, predictions, prior, bands, *, view_priors=None):
    result = {}
    for view in VIEWS:
        geom = records[view]["geometry_text"]
        pred = predictions[view]["text"]
        active = view_priors[view] if view_priors is not None else prior
        ungated = repair(geom, pred, "model", active, bands, require_evidence=False)
        candidates = {"ungated": ungated}
        candidates["model"] = (
            ungated
            if ungated[1]["triggered"]
            else repair(geom, pred, "model", active, bands)
        )
        for rule in ("length", "equal"):
            candidates[rule] = repair(geom, pred, rule, active, bands)
        # The construction program and the clean twin enter only after all choices are made.
        target = records["clean"]["messages"][-1]
        if records[view]["messages"][-1] != target:
            raise ValueError("Paired program declarations differ")
        truth = target["content"][0]["text"]
        raw, graph, ir = text_to_pattern(truth, geometry_text=geom)
        ref, _, ic = text_to_pattern(
            truth, geometry_text=records["clean"]["geometry_text"]
        )
        if schema_violations(ir + ic):
            raise ValueError("Invalid program reference")
        points = samples(raw)
        raw_score = score(raw, ref, points, graph)
        result[view] = {
            "raw_error": raw_score["mae_mm"],
            "raw_pass": raw_score["checks_pass"],
            "policies": {
                key: {**decision, **score(pattern, ref, points, graph)}
                for key, (pattern, decision) in candidates.items()
            },
        }
    return result


def contrast(rows, comparator, key):
    if not rows:
        return {"n": 0, "difference": None, "ci95": None, "gained": 0, "lost": 0}
    delta = np.array(
        [int(effects(r, "model")[key]) - int(effects(r, comparator)[key]) for r in rows]
    )
    boot = np.random.default_rng(0).choice(delta, (5000, len(rows))).mean(axis=1)
    return {
        "n": len(rows),
        "difference": float(delta.mean()),
        "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
        "gained": int((delta > 0).sum()),
        "lost": int((delta < 0).sum()),
    }


def summarize(cases):
    new = [r for r in cases if r["clean"]["raw_pass"] and not r["sparse"]["raw_pass"]]
    counts = {}
    for policy in ("model", *COMPARATORS):
        values = [effects(r, policy) for r in cases]
        counts[policy] = {k: sum(item[k] for item in values) for k in values[0]}
    return {
        "designs": len(cases),
        "new_failures": len(new),
        "counts": counts,
        "model_minus": {
            p: {
                "primary": contrast(cases, p, PRIMARY),
                "new_failures": contrast(new, p, NEW_FAILURE),
            }
            for p in COMPARATORS
        },
    }


def save(path, data):
    with TemporaryDirectory(dir=path.parent) as temp:
        stage = Path(temp) / path.name
        stage.write_text(json.dumps(data, indent=2, allow_nan=False))
        stage.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "prior", "bands", "official-manifest"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    study = args.study
    proto = json.loads((study / "protocol.json").read_text())
    ids = proto["ids"]
    official = json.loads(args.official_manifest.read_text())
    if (
        len(set(ids)) != 128
        or len(ids) != 128
        or proto["size"] != 128
        or set(ids).intersection(official["ids"])
        or len(official["ids"]) != 500
        or Path(official["adapter"]).parts[-2:] != tuple(proto["adapter"].split("/"))
        or official["revision"] != "cb107c3b385807e7aa7517e2e17d1240db811677"
    ):
        raise ValueError("Unexpected adapter, predictor, or replication roster")
    if (
        digest(args.prior) != proto["prior_sha256"]
        or digest(args.bands) != proto["bands_sha256"]
    ):
        raise ValueError("Training-only priors differ from the preregistered inputs")
    records, preds = {}, {}
    inputs = {
        "protocol": digest(study / "protocol.json"),
        "official": digest(args.official_manifest),
    }
    source = Path(__file__).resolve().parent
    for directory in (source, source.parent / "sewable"):
        for module in sorted(directory.rglob("*.py")):
            inputs[str(module.relative_to(source.parent))] = digest(module)
    for view in VIEWS:
        subset = study / (view + ".jsonl")
        outputs = study / ("pred_" + view)
        manifest = json.loads((outputs / "batch_protocol.json").read_text())
        same = (
            "adapter_sha256",
            "adapter_config_sha256",
            "config_sha256",
            "revision",
            "batch_size",
        )
        if (
            any(manifest[k] != official[k] for k in same)
            or manifest["ids"] != ids
            or digest(subset) != proto["subsets_sha256"][view]
            or manifest["records_sha256"] != proto["subsets_sha256"][view]
        ):
            raise ValueError(f"Unmatched frozen predictor or input in {view}")
        raw_preds = outputs / "raw.jsonl"
        records[view], preds[view] = by_id(subset), by_id(raw_preds)
        if list(records[view]) != ids or list(preds[view]) != ids:
            raise ValueError(f"Prediction or input roster differs in {view}")
        inputs[view] = digest(raw_preds)
    prior = load_models(args.prior)["conditional"]
    bands = training_bands(args.bands, "keyed")
    state = study / "repair_scores"
    state.mkdir(exist_ok=True)
    run = state / "inputs.json"
    if run.exists() and json.loads(run.read_text()) != inputs:
        raise ValueError("Score cache belongs to a different run")
    save(run, inputs)
    cases = []
    for i, gid in enumerate(ids):
        path = state / f"{i:03d}.json"
        if not path.exists():
            data = measure_pair(
                {v: records[v][gid] for v in VIEWS},
                {v: preds[v][gid] for v in VIEWS},
                prior,
                bands,
            )
            save(path, {"id": gid, **data})
        case = json.loads(path.read_text())
        if case["id"] != gid:
            raise ValueError("Cached design ID differs")
        cases.append(case)
    save(study / "paired_results.json", {**summarize(cases), "inputs": inputs})


if __name__ == "__main__":
    main()
