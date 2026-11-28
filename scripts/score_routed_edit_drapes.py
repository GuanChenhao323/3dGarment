"""Measure reference sensitivity of final surfaces and edit motion on newly repaired gathers."""

import argparse
import json
from pathlib import Path

from compare_drape_surfaces import directed, read_surface
from run_paired_drape import ROUTED_EDIT_METHODS
from score_drape_cohort import paired
from trace_draped_edit_displacement import case


def measure(study, gid):
    roots = {"first": study / "simulations", "repeat": study / "reference_repeat"}
    sid = gid.split("__")[-1]
    outputs = {}
    for key, root in roots.items():
        methods = ROUTED_EDIT_METHODS if key == "first" else ("reference",)
        for method in methods:
            for delta in (0, 5):
                arm = f"{method}_{delta}"
                record = json.loads((root / sid / arm / "result.json").read_text())
                if record["protocol"]["id"] != gid or record["protocol"]["arm"] != arm:
                    raise ValueError("Wrong garment or edit")
                outputs[key, arm] = record
    trace = case(
        study, gid, roots["repeat"], decompose=True, methods=ROUTED_EDIT_METHODS
    )
    quality = {}
    for (key, arm), r in outputs.items():
        result = r.get("drape", {})
        quality[f"{key}/{arm}"] = {
            k: result.get(k) for k in ("static", "self_collisions", "body_collisions")
        }
        quality[f"{key}/{arm}"].update(
            failure=r.get("failure"), edit_accepted=r["export"]["edit_accepted"]
        )
    data = {"id": gid, "quality": quality, "trace": trace, "surfaces": {}}
    cache = {}

    def surface(record):
        path = record["drape"]["final_mesh"]
        if path not in cache:
            cache[path] = read_surface(path, 10)
        return cache[path]

    for key in roots:
        ref = outputs[key, "reference_5"]
        if ref.get("failure"):
            continue
        values = {}
        for method in ROUTED_EDIT_METHODS[1:]:
            candidate = outputs["first", method + "_5"]
            if candidate.get("failure"):
                continue
            a, b = surface(candidate), surface(ref)
            values[method] = (
                directed(a, b, 20000, 0)["mean_mm"]
                + directed(b, a, 20000, 1)["mean_mm"]
            ) / 2
        data["surfaces"][key] = values
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    selected = json.loads((a.study / "selection.json").read_text())["selected"]
    ids = (a.study / "ids.txt").read_text().splitlines()
    if (
        not ids
        or len(ids) != len(set(ids))
        or ids != [g.split(":")[0] for g in selected]
    ):
        raise ValueError("Incomplete selected transfer cohort")
    cases = [measure(a.study, gid) for gid in ids]
    comparisons = {}
    for control in ("original", "raw_edit", "length"):
        result = {}
        for key in ("first", "repeat"):
            values = [r["surfaces"].get(key, {}) for r in cases]
            both = [r for r in values if "attributed" in r and control in r]
            result["final_surface_vs_" + key] = paired(
                [r["attributed"] for r in both], [r[control] for r in both]
            )
        good = 0
        for r in cases:
            methods = (control, "attributed")
            quality = [r["quality"][f"first/{m}_5"] for m in methods] + [
                r["quality"][f"{key}/reference_5"] for key in ("first", "repeat")
            ]
            clean_quality = all(
                q["edit_accepted"]
                and q["static"]
                and q["self_collisions"] == 0
                and q["body_collisions"] == 0
                and not q["failure"]
                for q in quality
            )
            if clean_quality and all(
                r["surfaces"][key]["attributed"] < r["surfaces"][key][control]
                for key in ("first", "repeat")
            ):
                good += 1
        result["strict_surface_gain_both_clean_references"] = good
        values = [
            r["trace"].get("components", {}).get("centered", {}).get("methods", {})
            for r in cases
        ]
        both = [r for r in values if "attributed" in r and control in r]
        result["centered_response_vs_repeat"] = paired(
            [r["attributed"] for r in both], [r[control] for r in both]
        )
        comparisons[control] = result
    with a.out.open("x") as out:
        json.dump(
            {"n_selected": len(ids), "attributed_minus": comparisons, "cases": cases},
            out,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
