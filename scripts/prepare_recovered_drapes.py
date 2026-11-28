"""Export bounded repairs for a selected mechanism study or an outcome-blind sample."""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

from compare_visible_repairs import full_prediction
from export_repair_spec import native_edges
from probe_budget_feasibility import probe
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.solver import SolverConfig, accepted, solve


def record_json(path, obj):
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError(f"Existing study record differs at {path}")
        return
    with path.open("x") as f:
        json.dump(obj, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "records",
        "predictions",
        "budget-dir",
        "repair-dir",
        "dataset",
        "out",
    ):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument(
        "--uniform-count",
        type=int,
        help="Sample frozen IDs by a deterministic hash, before reading outcomes",
    )
    ap.add_argument("--trace", type=Path, help="Sparse seam trace for the movement-recovery selection")
    args = ap.parse_args()
    if args.uniform_count is None and args.trace is None:
        ap.error("The movement-recovery selection uses --trace")
    preds = by_id(args.predictions)
    arms = ("model", "length")
    retries = {arm: by_id(args.budget_dir / f"all_{arm}.jsonl") for arm in arms}
    repairs = {arm: by_id(args.repair_dir / f"sparse_{arm}.jsonl") for arm in arms}
    for arm in arms:
        expected = [
            gid
            for gid, r in repairs[arm].items()
            if r.get("solver", {}).get("reason") == "moved_too_much"
        ]
        if list(retries[arm]) != expected:
            raise ValueError("Incomplete recovery output")
    cases = []
    with args.records.open() as f:
        rows = list(map(json.loads, islice(f, 500)))
    if len(rows) != 500:
        raise ValueError("Incomplete frozen records")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.uniform_count is not None:
        if not 1 <= args.uniform_count <= 500 or len({r["id"] for r in rows}) != 500:
            raise ValueError("Invalid sample size or frozen ID roster")

        def ordering(r):
            return hashlib.sha256(("seam-drape-cohort-v1/" + r["id"]).encode()).digest()

        selected = [(r, None) for r in sorted(rows, key=ordering)[: args.uniform_count]]
        eligible, group = len(rows), "uniform_frozen_sparse"
    else:
        traces = by_id(args.trace)
        for r in rows:
            gid = r["id"]
            trace = traces[gid]
            if not gid.startswith("garments_5000_0__default_body__") or retries[
                "model"
            ].get(gid, {}).get("selected") not in ("clipped", "optimized"):
                continue
            seams = [
                s
                for s in trace["seams"]
                if s["truth"] == "seam_equal"
                and s["injected"]
                and s["before_status"] == "fail"
            ]
            if seams and any(s["truth"] == "gather" for s in trace["seams"]):
                cases.append((r, min(seams, key=lambda s: s["pair"])))
        selected = cases[:3]
        if len(selected) != 3:
            raise ValueError("Insufficient eligible cases")
        eligible, group = len(cases), "model_budget_recovery"
    record_json(
        args.out / "selection.json",
        {
            "eligible": eligible,
            "cases": [
                {"id": r["id"].split(":")[0], "seam": s, "group": group}
                for r, s in selected
            ],
        },
    )
    for r, _ in selected:
        rid = r["id"]
        gid = rid.split(":")[0]
        batch, body, sid = gid.split("__")
        spec_name = f"{sid}_specification.json"
        native = json.loads((args.dataset / batch / body / sid / spec_name).read_text())
        geom = r["geometry_text"]
        geometry = json.loads(geom)
        if geometry.get("meta", {}).get("compact_mirror"):
            raise ValueError("This export requires fully supplied panels")
        # The decoder audits stitch coverage. These placeholder rows never enter a solve.
        placeholders = {
            "constraints": [["seam_equal", a, b] for a, b, *_ in geometry["stitches"]]
        }
        raw, _, issues = text_to_pattern(json.dumps(placeholders), geometry_text=geom)
        if schema_violations(issues):
            raise ValueError(issues)
        for arm in ("raw", *arms):
            p = raw
            decision = "raw"
            if arm != "raw" and "evaluation_failure" not in repairs[arm][rid]:
                g = full_prediction(
                    preds[rid]["text"], json.loads(geom)["stitches"], arm
                )
                p, graph, issues = text_to_pattern(json.dumps(g), geometry_text=geom)
                if schema_violations(issues):
                    raise ValueError(issues)
                retry = retries[arm].get(rid, {})
                if retry.get("selected") in ("clipped", "optimized"):
                    result, recovered = probe(r, preds[rid]["text"], 5.0, arm)
                    archive = json.loads(
                        (args.budget_dir / arm / retry["pattern"]).read_text()
                    )
                    if (
                        result["selected"] != retry["selected"]
                        or json.loads(json.dumps(recovered.to_json())) != archive
                    ):
                        raise ValueError("Could not reproduce certified geometry")
                    p, decision = recovered, result["selected"]
                elif repairs[arm][rid].get("accepted"):
                    result = solve(
                        p, graph, SolverConfig(max_move_mm=5, move_budget="fail")
                    )
                    if not accepted(result):
                        raise ValueError("Could not reproduce original solve")
                    p, decision = result.pattern, "standard"
            spec, err = native_edges(native, p)
            folder = args.out / sid / arm
            folder.mkdir(parents=True, exist_ok=True)
            record_json(folder / spec_name, spec)
            record_json(
                folder / "export.json",
                {
                    "id": gid,
                    "method": arm,
                    "decision": decision,
                    "roundtrip_max_mm": err,
                },
            )
    roster = "".join(r["id"].split(":")[0] + "\n" for r, _ in selected)
    path = args.out / "ids.txt"
    if path.exists():
        if path.read_text() != roster:
            raise ValueError("Existing roster differs from selection")
    else:
        with path.open("x") as f:
            f.write(roster)


if __name__ == "__main__":
    main()
