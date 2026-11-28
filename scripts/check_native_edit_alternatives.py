"""Evaluate the unedited source and both sizes of every fixed-fullness native draft."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

from measure_secondary_gather_edit import decode, source_variants
from prepare_recovered_drapes import record_json
from trace_sparse_repairs import by_id

from sewable.check import check_pattern
from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import _canon_copy, _canonical_panel


def check(pattern, graph):
    report = check_pattern(pattern, graph).to_json()
    levels = {key: report["summary"][key]["status"] for key in ("T0", "T1", "T2")}
    return {
        "levels": levels,
        "passed": all(v in ("pass", "warn") for v in levels.values()),
        "failures": [
            i for i in report["items"] if i["level"] in levels and i["status"] == "fail"
        ],
    }


def frozen_geometry(pattern, encoded):
    # The graph addresses SGSL vertices. Preserve full precision while applying its indexing.
    p = pattern.copy()
    if set(p.panels) != set(encoded.panels):
        raise ValueError("Frozen and native panel names differ")
    for name, panel in pattern.panels.items():
        vertices, endpoints, _ = _canonical_panel(panel)
        q = _canon_copy(panel, vertices, endpoints)
        other = encoded.panels[name]
        if q.endpoints != other.endpoints or [e.kind for e in q.edges] != [
            e.kind for e in other.edges
        ]:
            raise ValueError("Frozen and native edge order differ")
        p.panels[name] = q
    return p


def run(a):
    records = by_id(a.clean, 500)
    roster = a.roster.read_text().splitlines() if a.roster else None
    groups = (
        [(a.cohort, len(roster))]
        if roster is not None
        else [("gains9", 9), ("reference12", 12)]
    )
    for cohort, count in groups:
        directory = a.out / cohort
        directory.mkdir(parents=True, exist_ok=True)
        cases = sorted((a.fixed / cohort).glob("rand*.json"))
        if len(cases) != count:
            raise ValueError("Incomplete registered cohort")
        if roster is not None and (
            not count or {json.loads(p.read_text())["id"] for p in cases} != set(roster)
        ):
            raise ValueError("Source files differ from the supplied roster")
        for path in cases:
            x = json.loads(path.read_text())
            gid = x["id"]
            out = directory / path.name
            if out.exists():
                old = json.loads(out.read_text())
                if old["id"] != gid or old.get("protocol") != "canonical-ease-v1":
                    raise ValueError("Output belongs to another source or protocol")
                continue
            result = {"id": gid, "variants": {}, "feasible_pairs": []}
            result["protocol"] = "canonical-ease-v1"
            if x["solutions"]:
                batch, shape, sid = gid.split("__")
                folder = a.dataset / batch / shape / sid
                if any(
                    hashlib.sha256((folder / k).read_bytes()).hexdigest() != v
                    for k, v in x["files"].items()
                ):
                    raise ValueError("Source files differ from the original replay")
                record = records[gid + ":geo2con"]
                encoded, graph = decode(
                    record["messages"][-1]["content"][0]["text"],
                    record["geometry_text"],
                )
                p0 = load_garmentcode(folder / (sid + "_specification.json"))
                result["original"] = check(frozen_geometry(p0, encoded), graph)
                variants = source_variants(x, a.dataset, include_graphs=True)
                lengths = {}
                ease = {}
                viable = []
                for name, pair in variants.items():
                    trials = [
                        {
                            "frozen": check(frozen_geometry(p, encoded), graph),
                            "own": check(p, g),
                        }
                        for p, g in pair
                    ]
                    result["variants"][name] = trials
                    sol = next(s for s in x["solutions"] if s["controls"] == name)
                    other = sol["other_seams_at_5"]
                    if (
                        all(
                            t["frozen"]["passed"] and t["own"]["passed"] for t in trials
                        )
                        and other["ambiguous_or_changed_type_direction"] == 0
                        and other["gather_factors_changed_gt_1e-5"] == 0
                        and sol["partner_response_error_mm"] <= 1
                    ):
                        viable.append(name)
                    p = pair[1][0]
                    ease[name] = {
                        (tuple(c.args["a"]), tuple(c.args["b"])): c.args["r_max"]
                        for c in pair[1][1].by_type("ease")
                        if c.provenance == "harvested"
                    }
                    lengths[name] = {
                        (n, i): e.length()
                        for n, panel in p.panels.items()
                        for i, e in enumerate(panel.edges)
                    }
                excluded = {tuple(x["request"][k]) for k in ("short", "long")}
                for u, v in combinations(viable, 2):
                    diff = {
                        k: abs(l - lengths[v][k])
                        for k, l in lengths[u].items()
                        if k not in excluded
                    }
                    edge = max(diff, key=diff.get)
                    if ease[u].keys() != ease[v].keys():
                        raise ValueError(
                            "Eligible pair has different ease declarations"
                        )
                    result["feasible_pairs"].append(
                        {
                            "controls": [u, v],
                            "edge": edge,
                            "difference_mm": diff[edge],
                            "ease_bounds": [
                                {"seam": k, "a": ease[u][k], "b": ease[v][k]}
                                for k in sorted(ease[u])
                                if abs(ease[u][k] - ease[v][k]) > 1e-5
                            ],
                        }
                    )
            record_json(out, result)
            print(
                gid, len(result["variants"]), len(result["feasible_pairs"]), flush=True
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("fixed", "dataset", "clean", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--roster", type=Path)
    ap.add_argument("--cohort")
    args = ap.parse_args()
    if bool(args.roster) != bool(args.cohort):
        ap.error("Specify the cohort and its roster together")
    run(args)
