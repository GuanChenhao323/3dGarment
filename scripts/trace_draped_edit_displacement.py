"""Compare the displacement induced by an edit at matched seam locations in the rest mesh."""

import argparse
import json
from pathlib import Path

import numpy as np
from run_paired_drape import EDIT_METHODS
from score_drape_cohort import paired
from trace_draped_seams import extract_curves


def sample(rest, draped, n=128):
    segment = np.linalg.norm(np.diff(rest, axis=0), axis=1)
    keep = segment > 1e-8
    if not keep.any() or len(rest) != len(draped):
        raise ValueError("Cannot trace material coordinates on the seam")
    closed = np.linalg.norm(rest[-1] - rest[0]) < 1e-6
    ends = np.cumsum(segment[keep])
    fractions = (np.arange(n) + 0.5) / n if closed else np.linspace(0, 1, n)
    values = ends[-1] * fractions
    index = np.minimum(np.searchsorted(ends, values), len(ends) - 1)
    t = ((values - np.r_[0, ends[:-1]][index]) / segment[keep][index])[:, None]

    def points(v):
        return v[:-1][keep][index] + t * np.diff(v, axis=0)[keep][index]

    return points(rest), points(draped), closed


def register(reference, trial):
    base, _, closed = reference
    rest, draped, kind = trial
    if closed != kind:
        raise ValueError("Target seam closure changed")
    options = []
    for sign in (1, -1):
        for shift in range(len(rest) if closed else 1):
            selected = np.roll(np.arange(len(rest))[::sign], shift)
            mse = float(np.mean(np.sum((base - rest[selected]) ** 2, axis=1)))
            options.append((mse, sign, shift, selected))
    options.sort(key=lambda item: item[0])
    best, sign, shift, order = options[0]
    gap = float(np.sqrt(options[1][0]) - np.sqrt(best))
    return draped[order], {
        "rest_rms_mm": float(np.sqrt(best)),
        "next_alignment_gap_mm": gap,
        "closed": bool(closed),
        "orientation": sign,
        "phase": shift,
    }


def components(field):
    centroid = field.mean(axis=0, keepdims=True)
    return {"full": field, "centroid": centroid, "centered": field - centroid}


def energy(x, y):
    return float(np.mean(np.sum(x * y, axis=1)))


def case(study, gid, repeat=None, decompose=False, methods=EDIT_METHODS):
    sid = gid.split("__")[-1]
    base = study / "simulations" / sid
    curves, cache = {}, {}
    target = None
    arms = [f"{method}_{delta}" for method in methods for delta in (0, 5)]
    sources = [(arm, arm, base) for arm in arms]
    if repeat is not None:
        sources.extend((f"repeat_{n}", f"reference_{n}", repeat / sid) for n in (0, 5))
    for label, arm, folder in sources:
        r = json.loads((folder / arm / "result.json").read_text())
        if (r["protocol"]["id"], r["protocol"]["arm"]) != (gid, arm):
            raise ValueError("Wrong study arm")
        idx = r["export"]["stitch"]
        if target is not None and idx != target:
            raise ValueError("Target stitch changed")
        target = idx
        if r.get("failure"):
            continue
        mesh = Path(r["drape"]["final_mesh"])
        if label != arm:
            initial = json.loads((base / arm / "result.json").read_text())
            if (
                initial["protocol"] != r["protocol"]
                or (not initial.get("failure") and mesh.resolve() == Path(initial["drape"]["final_mesh"]).resolve())
            ):
                raise ValueError(
                    "Expected independent simulations of identical reference inputs"
                )
        if mesh not in cache:
            path = extract_curves(mesh.parent, sid, include_rest=True).get(idx)
            cache[mesh] = sample(*path) if path is not None else None
        if cache[mesh] is not None:
            curves[label] = cache[mesh]
    out = {"id": gid, "methods": {}, "alignment": {}}
    if "reference_0" not in curves or "reference_5" not in curves:
        return out
    aligned = {}
    for arm, curve in curves.items():
        aligned[arm], out["alignment"][arm] = register(curves["reference_0"], curve)
    ref = aligned["reference_5"] - aligned["reference_0"]
    reference_label = "reference_5"
    if repeat is not None:
        if "repeat_5" not in aligned or "repeat_0" not in aligned:
            return out
        repeated = aligned["repeat_5"] - aligned["repeat_0"]
        if decompose:
            first_parts, repeat_parts = components(ref), components(repeated)
            parts = {}
            for k, r1 in first_parts.items():
                r2 = repeat_parts[k]
                difference = r1 - r2
                parts[k] = {
                    "repeat_difference_sq_mm": energy(difference, difference),
                    "reference_inner_product_mm2": energy(r1, r2),
                    "repeat_motion_rms_mm": np.sqrt(energy(r2, r2)),
                    "methods": {},
                }
            if not np.isclose(
                parts["full"]["repeat_difference_sq_mm"],
                sum(
                    parts[k]["repeat_difference_sq_mm"]
                    for k in ("centroid", "centered")
                ),
            ):
                raise ValueError(
                    "Centroid and centered contributions do not sum to total variation"
                )
            out["components"] = parts
        out["response_repeat_difference_mm"] = float(
            np.linalg.norm(repeated - ref, axis=1).mean()
        )
        ref = repeated
        reference_label = "repeat_5"
    out["reference_motion_mm"] = float(np.linalg.norm(ref, axis=1).mean())
    for method in methods[1:]:
        if method + "_5" not in aligned or method + "_0" not in aligned:
            continue
        delta = aligned[method + "_5"] - aligned[method + "_0"]
        if decompose:
            for k, err in components(delta - ref).items():
                out["components"][k]["methods"][method] = np.sqrt(energy(err, err))
        method_error = float(np.linalg.norm(delta - ref, axis=1).mean())
        out["methods"][method] = {
            "response_error_mm": method_error,
            "zero_response_error_mm": out["reference_motion_mm"],
            "end_position_error_mm": float(
                np.linalg.norm(
                    aligned[method + "_5"] - aligned[reference_label], axis=1
                ).mean()
            ),
            "own_motion_mm": float(np.linalg.norm(delta, axis=1).mean()),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument(
        "--repeat", type=Path, help="Independent reference-only simulator output"
    )
    ap.add_argument(
        "--decompose",
        action="store_true",
        help="Separate rigid translation of the seam centroid from residual material motion",
    )
    args = ap.parse_args()
    if args.decompose and not args.repeat:
        ap.error("Component analysis requires two reference runs")
    ids = (args.study / "ids.txt").read_text().splitlines()
    selected = json.loads((args.study / "selection.json").read_text())["selected"]
    if len(ids) != 12 or ids != [x.split(":")[0] for x in selected]:
        raise ValueError("Wrong edit study roster")
    rows = [case(args.study, gid, args.repeat, args.decompose) for gid in ids]
    summary = {}
    if args.repeat:
        common = [r for r in rows if "reference_motion_mm" in r]
        summary["original_reference_vs_zero_response"] = paired(
            [r["response_repeat_difference_mm"] for r in common],
            [r["reference_motion_mm"] for r in common],
        )
        if args.decompose and common:
            summary["components"] = {}
            for k in ("full", "centroid", "centered"):
                items = [r["components"][k] for r in common]
                values = np.array([v["reference_inner_product_mm2"] for v in items])
                draws = (
                    np.random.default_rng(0)
                    .choice(values, (5000, len(values)))
                    .mean(axis=1)
                )
                entry = {
                    "garments": len(items),
                    "mean_repeat_difference_sq_mm": np.mean(
                        [v["repeat_difference_sq_mm"] for v in items]
                    ),
                    "mean_reference_inner_product_mm2": values.mean(),
                    "inner_product_ci95_mm2": np.percentile(
                        draws, [2.5, 97.5]
                    ).tolist(),
                }
                for method in EDIT_METHODS[1:]:
                    matched = [v for v in items if method in v["methods"]]
                    entry[method + "_vs_stationary_rms"] = paired(
                        [v["methods"][method] for v in matched],
                        [v["repeat_motion_rms_mm"] for v in matched],
                    )
                for kind in ("bounded", "localized"):
                    m, rule = "model_" + kind, "length_" + kind
                    both = [
                        v["methods"]
                        for v in items
                        if m in v["methods"] and rule in v["methods"]
                    ]
                    entry[m + "_minus_" + rule + "_rms"] = paired(
                        [v[m] for v in both], [v[rule] for v in both]
                    )
                summary["components"][k] = entry
    for m in EDIT_METHODS[1:]:
        methods = [r["methods"][m] for r in rows if m in r["methods"]]
        summary[m + "_vs_zero_response"] = paired(
            [r["response_error_mm"] for r in methods],
            [r["zero_response_error_mm"] for r in methods],
        )
    for a, b in (
        ("model_bounded", "length_bounded"),
        ("model_localized", "length_localized"),
        ("model_localized", "model_bounded"),
    ):
        both = [r["methods"] for r in rows if a in r["methods"] and b in r["methods"]]
        summary[a + "_minus_" + b] = paired(
            [r[a]["response_error_mm"] for r in both],
            [r[b]["response_error_mm"] for r in both],
        )
    with args.out.open("x") as stream:
        json.dump({"summary": summary, "cases": rows}, stream, indent=2)


if __name__ == "__main__":
    main()
