"""Prepare a native three-dimensional study of certified movement-budget recoveries."""

import argparse
import json
from itertools import islice
from pathlib import Path

from compare_visible_repairs import full_prediction
from export_repair_spec import native_edges
from probe_budget_feasibility import probe
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.solver import SolverConfig, accepted, solve


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "predictions", "budget-dir", "repair-dir", "trace", "dataset", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    args = ap.parse_args()
    traces, preds = by_id(args.trace), by_id(args.predictions)
    arms = ("model", "length")
    retries = {arm: by_id(args.budget_dir / f"all_{arm}.jsonl") for arm in arms}
    repairs = {arm: by_id(args.repair_dir / f"sparse_{arm}.jsonl") for arm in arms}
    for arm in arms:
        expected = [
            gid for gid, r in repairs[arm].items() if r.get("solver", {}).get("reason") == "moved_too_much"
        ]
        if list(retries[arm]) != expected:
            raise ValueError("Incomplete recovery output")
    cases = []
    with args.records.open() as f:
        rows = list(map(json.loads, islice(f, 500)))
    if len(rows) != 500:
        raise ValueError("Incomplete frozen records")
    for r in rows:
        gid = r["id"]
        trace = traces[gid]
        if not gid.startswith("garments_5000_0__default_body__") or retries["model"].get(gid, {}).get(
            "selected"
        ) not in ("clipped", "optimized"):
            continue
        seams = [
            s
            for s in trace["seams"]
            if s["truth"] == "seam_equal" and s["injected"] and s["before_status"] == "fail"
        ]
        if seams and any(s["truth"] == "gather" for s in trace["seams"]):
            cases.append((r, min(seams, key=lambda s: s["pair"])))
    args.out.mkdir(parents=True, exist_ok=True)
    selected = cases[:3]
    if len(selected) != 3:
        raise ValueError("Insufficient eligible cases")
    with (args.out / "selection.json").open("x") as f:
        json.dump(
            {
                "eligible": len(cases),
                "cases": [
                    {"id": r["id"].split(":")[0], "seam": s, "group": "model_budget_recovery"}
                    for r, s in selected
                ],
            },
            f,
            indent=2,
        )
    for r, _ in selected:
        rid = r["id"]
        gid = rid.split(":")[0]
        batch, body, sid = gid.split("__")
        spec_name = f"{sid}_specification.json"
        native = json.loads((args.dataset / batch / body / sid / spec_name).read_text())
        geom = r["geometry_text"]
        for arm in ("raw", *arms):
            g = full_prediction(
                preds[rid]["text"], json.loads(geom)["stitches"], arm if arm != "raw" else "model"
            )
            p, graph, issues = text_to_pattern(json.dumps(g), geometry_text=geom)
            if schema_violations(issues):
                raise ValueError(issues)
            decision = "raw"
            if arm != "raw":
                retry = retries[arm].get(rid, {})
                if retry.get("selected") in ("clipped", "optimized"):
                    result, recovered = probe(r, preds[rid]["text"], 5.0, arm)
                    archive = json.loads((args.budget_dir / arm / retry["pattern"]).read_text())
                    if (
                        result["selected"] != retry["selected"]
                        or json.loads(json.dumps(recovered.to_json())) != archive
                    ):
                        raise ValueError("Could not reproduce certified geometry")
                    p, decision = recovered, result["selected"]
                elif repairs[arm][rid].get("accepted"):
                    result = solve(p, graph, SolverConfig(max_move_mm=5, move_budget="fail"))
                    if not accepted(result):
                        raise ValueError("Could not reproduce original solve")
                    p, decision = result.pattern, "standard"
            spec, err = native_edges(native, p)
            folder = args.out / sid / arm
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / spec_name).open("x") as f:
                json.dump(spec, f)
            with (folder / "export.json").open("x") as f:
                json.dump({"id": gid, "method": arm, "decision": decision, "roundtrip_max_mm": err}, f)
    with (args.out / "ids.txt").open("x") as f:
        f.writelines(r["id"].split(":")[0] + "\n" for r, _ in selected)


if __name__ == "__main__":
    main()
