"""Simulate both rest-metric corrections on the identical welded CAD and body."""

import argparse
import hashlib
import json
from pathlib import Path

from prepare_recovered_drapes import record_json
from run_paired_drape import compute


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(a):
    audit = json.loads((a.audit / "summary.json").read_text())
    reg = {
        "audit": digest(a.audit / "summary.json"),
        "config": digest(a.config),
        "modes": ["metric_projection", "face_chart"],
        "source": digest(Path(__file__)),
        "face_source": digest(Path(__file__).with_name("native_face_rest_metrics.py")),
        "criterion": "all unique meshable specifications with at least one impossible shared triangle rest metric",
        "limit": a.limit,
    }
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", reg)
    outcomes = {}
    completed = 0
    for gid, arms in audit.items():
        batch, body, sid = gid.split("__")
        fname = sid + "_specification.json"
        case = {}
        for arm, stats in arms.items():
            invalid = stats.get("invalid", [])
            if not invalid:
                continue
            sig = stats["sha256"]
            if sig in case:
                outcomes[gid + "/" + arm] = dict(same_geometry_as=case[sig])
                continue
            if a.limit is not None and completed >= a.limit:
                continue
            path = (
                a.dataset / batch / body / sid
                if arm == "native"
                else a.variants / sid / arm
            ) / fname
            base = json.loads((a.baseline / sid / arm / "result.json").read_text())
            if (
                digest(path) != sig
                or base["protocol"]["spec_sha256"] != sig
                or base["protocol"]["config_sha256"] != reg["config"]
            ):
                raise ValueError("Different audited baseline")
            case[sig] = arm
            completed += 1
            row = {
                "shared_failure": base.get("failure"),
                "impossible_faces": len(invalid),
                "policies": {},
            }
            for policy in reg["modes"]:
                folder = a.out / sid / arm / policy
                folder.mkdir(parents=True, exist_ok=True)
                file = folder / "result.json"
                proto = {
                    "id": gid,
                    "arm": arm,
                    "spec_sha256": sig,
                    "config_sha256": reg["config"],
                    "policy": policy,
                }
                if not file.exists():
                    a.invalid_face_metric = policy
                    result = compute(
                        path,
                        a.dataset / batch / body / sid / (sid + "_sim.ply"),
                        folder,
                        a,
                    )
                    record_json(file, {**result, "protocol": proto})
                rec = json.loads(file.read_text())
                if proto != rec["protocol"]:
                    raise ValueError("Wrong variant")
                m = {"failure": rec.get("failure")}
                if not rec.get("failure"):
                    dr = rec["drape"]
                    if dr["invalid_face_metric"]["replaced"] != len(invalid):
                        raise ValueError(
                            "Mismatch between offline and native intervention"
                        )
                    m.update(
                        {
                            k: dr[k]
                            for k in (
                                "static",
                                "body_collisions",
                                "self_collisions",
                                "frame",
                            )
                        }
                    )
                    m["surface_error_to_dataset_mm"] = (
                        sum(
                            rec["distance"][k]["mean_mm"]
                            for k in (
                                "candidate_to_reference",
                                "reference_to_candidate",
                            )
                        )
                        / 2
                    )
                row["policies"][policy] = m
            outcomes[gid + "/" + arm] = row
    record_json(a.out / "summary.json", outcomes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "audit",
        "variants",
        "baseline",
        "dataset",
        "config",
        "system-dir",
        "texture",
        "out",
    ):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--idle-card", action="store_true")
    run(p.parse_args())
