"""Cross repair-time and edit-time gather amounts on the six preselected native edit targets."""

import argparse
import hashlib
import json
from pathlib import Path

from calibrate_seam_residuals import relations
from compare_visible_repairs import pair, substituted_target
from evaluate_contextual_seam_lengths import selected_rows
from export_repair_spec import native_edges
from learn_paired_panel_repairs import implicated_edges, load, proposed
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from repair_single_endpoint import choices, guarded_proposal
from repair_with_contextual_amounts import (
    bilateral,
    repair_from_peer_amount,
    sleeve_halves,
)
from score_paired_panel_repairs import grade_edit


def run(a):
    proto = json.loads((a.trace / "protocol.json").read_text())
    if (
        not proto["contextual_amounts"]
        or hashlib.sha256(a.weights.read_bytes()).hexdigest() != proto["weights"]
    ):
        raise ValueError("Unmatched repair trace")
    models, _ = load(a.weights)
    cases = []
    for gid in proto["ids"]:
        src = json.loads((a.trace / (gid.split("__")[-1] + ".json")).read_text())
        if src["id"] != gid:
            raise ValueError("Unmatched native trace")
        if src["pair"]:
            cases.append(src)
    ids = {s["id"] + ":geo2con" for s in cases}
    damaged, pred = (selected_rows(p, None, ids) for p in (a.damaged, a.predictions))
    results = []
    if any((a.drape_case, a.drape_out, a.donor)):
        if not all((a.drape_case, a.drape_out, a.donor)) or a.drape_case not in {
            s["id"] for s in cases
        }:
            raise ValueError(
                "A drape export requires a matched eligible case, output and donor"
            )
        from prepare_localized_drape_cohort import link

        sid = a.drape_case.split("__")[-1]
        dest = a.drape_out / sid
        dest.mkdir(parents=True, exist_ok=True)
        ids_path = a.drape_out / "ids.txt"
        if ids_path.exists() and ids_path.read_text().splitlines() != [a.drape_case]:
            raise ValueError("Existing drape roster differs")
        if not ids_path.exists():
            ids_path.write_text(a.drape_case + "\n")
        link(a.donor / sid / "raw", dest / "raw")
        result = a.drape_out / "simulations" / sid
        result.mkdir(parents=True, exist_ok=True)
        for arm_name in ("native", "raw"):
            donor = a.donor / "simulations" / sid / arm_name
            if not (donor / "result.json").is_file():
                raise ValueError("Native/raw donor has not completed")
            link(donor, result / arm_name)
    for s in cases:
        gid = s["id"]
        rid = gid + ":geo2con"
        batch, body, sid = gid.split("__")
        r = damaged[rid]
        geo = json.loads(r["geometry_text"])
        truth = r["messages"][-1]["content"][0]["text"]
        raw, oracle = decode(truth, r["geometry_text"])
        text = pred[rid]["text"]
        gl = relations(text)
        k = pair(*s["pair"])
        decl = relations(truth)[k][0]
        case = {"long": decl[1], "short": decl[2]}
        native = json.loads(
            (a.dataset / batch / body / sid / (sid + "_specification.json")).read_text()
        )
        old, _ = proposed(raw, geo, {}, models, "geometry", implicated_edges(geo, gl))
        guard, _ = guarded_proposal(
            raw, choices(raw, geo, gl, models, 10, with_keys=True), gl, True
        )
        for method, updates in (
            ("quieter_peer", bilateral(geo, gl, models)["quieter_peer"]),
            ("sleeve_half_geometry", sleeve_halves(geo, gl)["sleeve_half_geometry"]),
        ):
            repaired = repair_from_peer_amount(raw, geo, gl, models, old, method)
            for name, pattern in (("generator", guard), (method, repaired)):
                spec, _ = native_edges(native, pattern)
                arm = s["arms"][name]
                if hashlib.sha256(json.dumps(spec).encode()).hexdigest() != arm["spec"]:
                    raise ValueError("Replayed CAD differs from native trial")
                if gid == a.drape_case:
                    directory = a.drape_out / sid / name
                    directory.mkdir(exist_ok=True)
                    record_json(directory / (sid + "_specification.json"), spec)
                    record_json(
                        directory / "export.json",
                        {
                            "id": gid,
                            "arm": name,
                            "target": list(map(list, k)),
                            "trace_sha256": arm["spec"],
                            "selection": "newly recovered target, failed common-graph edit",
                        },
                    )
                for scope in ("original", "target", "all"):
                    revised = json.loads(text)
                    for c in revised["constraints"]:
                        if c[0] == "gather":
                            edge = tuple(map(tuple, c[1:3]))
                            if edge in updates and (
                                scope == "all"
                                or (scope == "target" and pair(*edge) == k)
                            ):
                                c[3] = updates[edge]
                    try:
                        constraint = substituted_target(
                            json.loads(truth), geo["stitches"], json.dumps(revised)
                        )
                        _, eg = decode(json.dumps(constraint), r["geometry_text"])
                        edit = grade_edit(pattern, eg, oracle, raw, case, decl[3])
                        error = None
                    except (
                        KeyError,
                        ValueError,
                        RuntimeError,
                        ArithmeticError,
                        TypeError,
                        IndexError,
                    ) as exc:
                        edit = []
                        error = repr(exc)
                    if scope == "original" and edit != arm.get("edit", []):
                        raise ValueError("Frozen common-graph edit replay differs")
                    results.append(
                        {
                            "id": gid,
                            "method": method,
                            "geometry": name,
                            "scope": scope,
                            "pair": list(map(list, k)),
                            "target_pass": arm["target_pass"],
                            "lost": arm["lost"],
                            "meshed": arm["mesh"]["success"],
                            "updated_target": any(pair(*edge) == k for edge in updates),
                            "edit": edit,
                            "failure": error,
                        }
                    )
    record_json(a.out, {"designs": len(cases), "trials": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("trace", "weights", "damaged", "predictions", "dataset", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--drape-case")
    p.add_argument("--drape-out", type=Path)
    p.add_argument("--donor", type=Path)
    run(p.parse_args())
