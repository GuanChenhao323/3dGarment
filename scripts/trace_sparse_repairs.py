"""Trace the same visible stitches from injected geometry through prediction and repair."""
import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
from pathlib import Path

import numpy as np

from sewable.check import check_pattern
from sewable.core import Pattern
from sewable.gen.schema import pattern_to_obj, schema_violations, text_to_pattern
from compare_visible_repairs import SEAMS, pair


def by_id(path, limit=None):
    with path.open() as stream:
        rows = list(map(json.loads, islice(stream, limit)))
    index = {r["id"]: r for r in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate ID in {path}")
    return index


def seam_checks(items):
    checks = {}
    for item in items:
        if item["check"] not in ("seam_length", "ease_ratio", "gather_ratio"):
            continue
        refs = list(zip(item["ids"]["panels"], item["ids"]["edges"]))
        key = pair(*refs)
        if key in checks:
            raise ValueError(f"Duplicate check for {key}")
        checks[key] = item
    return checks


def predicted_types(record):
    types = defaultdict(list)
    try:
        for row in json.loads(record["text"])["constraints"]:
            if row[0] in SEAMS:
                types[pair(row[1], row[2])].append(row[0])
    except (KeyError, TypeError, ValueError, IndexError):
        return {}
    return {k: v[0] if len(v) == 1 else "multiple" for k, v in types.items()}


def measured_log_ratio(item):
    if not item:
        return None
    a, b = item["ids"]["La"], item["ids"]["Lb"]
    return float(np.log(a / b)) if min(a, b) > 0 else None


def trace(record, clean, native, arms):
    geom = record["geometry_text"]
    source = record["messages"][-1]["content"][0]["text"]
    pattern, reference, errors = text_to_pattern(source, geometry_text=geom)
    if schema_violations(errors):
        raise ValueError(f"Invalid reference geometry: {errors}")
    raw = seam_checks(check_pattern(pattern, reference).to_json()["items"])
    if clean["messages"][-1] != record["messages"][-1]:
        raise ValueError("Clean and sparse target mismatch")
    clean_pattern, clean_reference, errors = text_to_pattern(source, geometry_text=clean["geometry_text"])
    if schema_violations(errors):
        raise ValueError(f"Invalid clean reference: {errors}")
    clean_checks = seam_checks(check_pattern(clean_pattern, clean_reference).to_json()["items"])
    native_pairs = pattern_to_obj(Pattern.from_json(native["pattern"]), canonical=False)["stitches"]
    ordered = [pair(a, b) for a, b, *_ in native_pairs]
    visible = {pair(a, b) for a, b, *_ in json.loads(geom)["stitches"]}
    if (visible != set(ordered) or len(ordered) != len(visible)
            or raw.keys() != visible or clean_checks.keys() != visible):
        raise ValueError("Native stitch index, encoded pairs and raw grades must agree")
    injected = {ordered[e["stitch"]] for e in record["meta"]["perturb_geometry"]["seam_errors"]}
    checks = {arm: seam_checks(result.get("seam_checks", [])) for arm, (result, _) in arms.items()}
    predicted = {arm: predicted_types(pred) for arm, (_, pred) in arms.items()}
    logs = []
    for key, before in raw.items():
        kind = before["ids"]["type"]
        row = {"pair": key, "truth": kind, "injected": key in injected,
               "before_status": before["status"], "before_value": before["value"], "unit": before["unit"],
               "before_log_ratio": measured_log_ratio(before), "clean_log_ratio": measured_log_ratio(clean_checks[key])}
        for arm, (result, _) in arms.items():
            candidate = checks[arm].get(key, {})
            row[arm] = {"label": predicted[arm].get(key, "missing"),
                        "candidate_status": candidate.get("status"), "candidate_value": candidate.get("value"),
                        "candidate_log_ratio": measured_log_ratio(candidate)}
        logs.append(row)
    return {"id": record["id"], "garment": {arm: {"accepted": r.get("accepted", False), "joint": r["joint"],
            "error": r.get("evaluation_failure")} for arm, (r, _) in arms.items()}, "seams": logs}


def metrics(record, arm):
    c = Counter()
    garment = record["garment"][arm]
    c["garments"] = 1
    c["joint"] = int(garment["joint"])
    c["accepted"] = int(garment["accepted"])
    for row in record["seams"]:
        typ = row["truth"]
        group = "injected_equal" if row["injected"] and typ == "seam_equal" else typ
        before_ok = row["before_status"] in ("pass", "warn")
        after_ok = row[arm]["candidate_status"] in ("pass", "warn")
        c[group + "_n"] += 1
        c[group + "_rawfail"] += not before_ok
        c[group + "_rescued"] += not before_ok and garment["accepted"] and after_ok
        c[group + "_rescued_joint"] += not before_ok and garment["joint"] and after_ok
        c[group + "_rawok"] += before_ok
        c[group + "_lost"] += before_ok and garment["accepted"] and not after_ok
        c[group + "_label_correct"] += row[arm]["label"] == typ
    return c


def summarize(rows, compared="model", reference="length"):
    rng = np.random.default_rng(0)
    draws = rng.integers(len(rows), size=(2000, len(rows)))
    counts = {arm: [metrics(r, arm) for r in rows] for arm in (compared, reference)}
    summary = {arm: dict(sum(cs, Counter())) for arm, cs in counts.items()}
    ci = {}
    outcomes = [("joint", "garments"), ("injected_equal_rescued", "injected_equal_rawfail"),
                ("gather_lost", "gather_rawok"), ("ease_lost", "ease_rawok")]
    for num, den in outcomes:
        d = np.array([r[den] for r in counts[compared]])
        n = np.array([a[num]-b[num] for a, b in zip(counts[compared], counts[reference])])
        if d.sum():
            den_boot = d[draws].sum(axis=1)
            good = den_boot > 0
            diff = 100 * n[draws].sum(axis=1)[good] / den_boot[good]
            ci[num] = [100 * n.sum() / d.sum(), *np.percentile(diff, [2.5, 97.5])]
    summary["paired_difference_pp_and_95ci"] = ci
    # Equality is allowed within a declared ease interval. Separately measure
    # change in the actual directed seam ratio against the paired clean input.
    preservation = {}
    for kind in ("ease", "gather"):
        stats = []
        for record in rows:
            total = Counter()
            for seam in record["seams"]:
                if seam["truth"] != kind:
                    continue
                total["targets"] += 1
                vals = {"raw": seam["before_log_ratio"]}
                for arm in counts:
                    vals[arm] = (seam[arm]["candidate_log_ratio"] if record["garment"][arm]["accepted"]
                                 else vals["raw"])
                ref = seam["clean_log_ratio"]
                if ref is None or None in vals.values():
                    continue
                total["common"] += 1
                for arm, value in vals.items():
                    total[arm] += abs(value - ref)
            stats.append(total)
        combined = {key: sum(row[key] for row in stats) for key in ("targets", "common", "raw", compared, reference)}
        if combined["common"]:
            n = np.array([r[compared] - r[reference] for r in stats])
            d = np.array([r["common"] for r in stats])
            denom = d[draws].sum(axis=1)
            mask = denom > 0
            preservation[kind] = {"targets": combined["targets"], "common": combined["common"],
                "mean_absolute_log_ratio_error": {a: combined[a]/combined["common"] for a in ("raw", compared, reference)},
                f"{compared}_minus_{reference}_95ci": list(np.percentile(n[draws].sum(axis=1)[mask]/denom[mask], [2.5, 97.5]))}
    summary["clean_geometry_preservation"] = preservation
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "clean", "harvest", "model-repairs", "length-repairs", "model-labels", "length-labels", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()
    inputs = by_id(args.records, args.limit)
    if len(inputs) != args.limit:
        raise ValueError("Incomplete frozen record range")
    natives = by_id(args.harvest)
    clean = by_id(args.clean, args.limit)
    repairs = {a: by_id(getattr(args, a + "_repairs"), args.limit) for a in ("length", "model")}
    labels = {a: by_id(getattr(args, a + "_labels"), args.limit) for a in repairs}
    if any(table.keys() != inputs.keys() for table in [clean, *repairs.values(), *labels.values()]):
        raise ValueError("Input IDs and repair/prediction IDs differ")
    rows = []
    with args.out.open("x") as out:
        for key, rec in inputs.items():
            row = trace(rec, clean[key], natives[rec["garment_id"]], {a: (repairs[a][key], labels[a][key]) for a in repairs})
            print(json.dumps(row), file=out)
            rows.append(row)
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
