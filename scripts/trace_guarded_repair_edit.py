"""Trace localization into assembly and a prescribed edit on the same selected garment."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair, substituted_target
from evaluate_contextual_seam_lengths import selected_rows
from export_repair_spec import native_edges
from learn_paired_panel_repairs import implicated_edges, load, proposed
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from probe_collapsed_seams import native_mesh
from repair_single_endpoint import choices, guarded_proposal
from score_paired_panel_repairs import grade_edit
from score_repair_geometry import samples


def run(a):
    roster = json.loads((a.study / "roster.json").read_text())
    if (
        len(roster["selected"]) != 35
        or hashlib.sha256(a.weights.read_bytes()).hexdigest() != roster["weights"]
    ):
        raise ValueError("Unexpected preselected cohort or regressor")
    if hashlib.sha256(a.config.read_bytes()).hexdigest() != roster["config"]:
        raise ValueError("Different native mesh config")
    ids = {gid + ":geo2con" for gid in roster["selected"]}
    clean, dam, gen, named = (
        selected_rows(p, None, ids) for p in (a.clean, a.damaged, a.generator, a.named)
    )
    models, _ = load(a.weights)
    res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "ids": roster["selected"],
            "weights": roster["weights"],
            "config": roster["config"],
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "target": "one hash-selected newly broken gather per design",
            "contextual_amounts": a.contextual_amounts,
        },
    )
    for gid in roster["selected"]:
        rid = gid + ":geo2con"
        batch, body, sid = gid.split("__")
        f = a.out / (sid + ".json")
        if f.exists():
            continue
        t = clean[rid]["messages"][-1]["content"][0]["text"]
        g = dam[rid]["geometry_text"]
        if clean[rid]["messages"][-1] != dam[rid]["messages"][-1]:
            raise ValueError("Unequal twin programs")
        raw, oracle = decode(t, g)
        pristine, _ = decode(t, clean[rid]["geometry_text"])
        geo = json.loads(g)
        pt = gen[rid]["text"]
        gl = relations(pt)
        nl = relations(named[rid]["text"])
        original = json.loads(
            (a.dataset / batch / body / sid / (sid + "_specification.json")).read_text()
        )
        before, _ = valid_seams(raw, oracle)
        ref = samples(pristine)
        groups = json.loads((a.study / sid / "groups.json").read_text())
        targets = [pair(*k) for k, grp in groups if grp == "newly_failed_gather"]
        seam = (
            min(
                targets,
                key=lambda k: hashlib.sha256(json.dumps([rid, k]).encode()).digest(),
            )
            if targets
            else None
        )
        eg = None
        if seam:
            try:
                _, eg = decode(
                    json.dumps(substituted_target(json.loads(t), geo["stitches"], pt)),
                    g,
                )
            except (KeyError, ValueError, TypeError, IndexError):
                pass
        hard, _ = proposed(raw, geo, {}, models, "geometry", implicated_edges(geo, gl))
        arms = {"raw": raw, "hard_generator": hard}
        for kind, labels in (("generator", gl), ("named", nl)):
            arms[kind], _ = guarded_proposal(
                raw, choices(raw, geo, labels, models, 10, with_keys=True), labels, True
            )
        if a.contextual_amounts:
            from repair_with_contextual_amounts import repair_from_peer_amount

            for source in ("quieter_peer", "sleeve_half_geometry"):
                arms[source] = repair_from_peer_amount(
                    raw, geo, gl, models, hard, source
                )
        result = {}
        with TemporaryDirectory(dir=a.out) as tmp:
            path = Path(tmp) / (sid + "_specification.json")
            cache = {}
            for arm, q in arms.items():
                spec, _ = native_edges(original, q)
                data = json.dumps(spec)
                digest = hashlib.sha256(data.encode()).hexdigest()
                if digest not in cache:
                    path.write_text(data)
                    cache[digest] = native_mesh(path, res)
                valid, whole = valid_seams(q, oracle)
                row = {
                    "mesh": cache[digest],
                    "spec": digest,
                    "lost": len(before - valid),
                    "whole": whole,
                    "mae": float(np.linalg.norm(samples(q) - ref, axis=1).mean()),
                }
                if arm in ("hard_generator", "raw"):
                    name = "generator" if arm == "hard_generator" else "raw"
                    if (
                        json.loads((a.study / sid / name / path.name).read_text())
                        != spec
                    ):
                        raise ValueError("Archived hard or raw CAD mismatch")
                if seam:
                    row["target_pass"] = seam in valid
                    decl = relations(t)[seam][0]
                    if eg is None:
                        row["edit_failure"] = "unavailable graph"
                    else:
                        try:
                            row["edit"] = grade_edit(
                                q,
                                eg,
                                oracle,
                                raw,
                                {"long": decl[1], "short": decl[2]},
                                decl[3],
                            )
                        except (
                            ArithmeticError,
                            RuntimeError,
                            KeyError,
                            ValueError,
                            TypeError,
                            IndexError,
                        ) as exc:
                            row["edit_failure"] = repr(exc)
                result[arm] = row
        record_json(
            f, {"id": gid, "pair": seam, "broken_gathers": len(targets), "arms": result}
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "study",
        "dataset",
        "weights",
        "config",
        "clean",
        "damaged",
        "generator",
        "named",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--contextual-amounts", action="store_true")
    run(p.parse_args())
