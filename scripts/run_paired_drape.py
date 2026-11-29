"""Evaluate prepared raw, model and length variants alongside each native positive control."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from run_chunked_validation import gpu_readings, select_card

EDIT_METHODS = ("reference", "model_bounded", "length_bounded", "model_localized", "length_localized")
EDIT_ARMS = tuple(f"{method}_{delta}" for method in EDIT_METHODS for delta in (0, 5))
ROUTED_EDIT_METHODS = ("reference", "raw_edit", "original", "attributed", "length")


def run_native_command(cmd, uid, system_dir, log, monitor):
    params = dict(cwd=system_dir, env=dict(os.environ, CUDA_VISIBLE_DEVICES=uid),
                  stdout=log, stderr=subprocess.STDOUT)
    if not monitor:
        return subprocess.run(cmd, check=False, **params).returncode
    minimum = gpu_readings()[uid][1]
    with subprocess.Popen(cmd, **params) as worker:
        while worker.poll() is None:
            free = gpu_readings()[uid][1]
            minimum = min(minimum, free)
            if free < 20 * 1024:
                worker.terminate()
                worker.wait()
                raise RuntimeError(f"Native pilot yielded at {free} MiB free; incomplete drape")
            try:
                worker.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        print(f"Minimum sampled free device memory: {minimum} MiB", file=log, flush=True)
        return worker.returncode


def compute(spec, reference, output, args, registration=None, topology_registration=None,
            source_drape=None, continue_drape=False):
    scripts = Path(__file__).resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    sim = [
        sys.executable,
        "-u",
        str(scripts / "simulate_garmentcode_control.py"),
        "--spec",
        str(spec),
        "--out",
        str(output),
        "--config",
        str(args.config),
        "--texture",
        str(args.texture),
    ]
    collider = getattr(args, "body_collider", None)
    if collider is not None:
        sim.extend(["--body-collider", str(collider), "--body-measurements", str(args.body_measurements)])
    if registration is not None:
        sim.extend(["--registration", str(registration)])
    if topology_registration is not None:
        sim.extend(["--topology-registration", str(topology_registration)])
    if source_drape is not None:
        sim.extend(["--source-drape", str(source_drape)])
        if continue_drape:
            sim.append("--continue-drape")
    face_policy = getattr(args, "invalid_face_metric", None)
    if face_policy:
        sim.extend(["--invalid-face-metric", face_policy])
    with (output / "solver.log").open("a") as log:
        if not (output / "drape.json").is_file():
            secondary = getattr(args, "secondary_card", False)
            idle_only = getattr(args, "idle_card", False)
            if secondary:
                admission = select_card(40, 48)
            elif idle_only:
                admission = select_card(idle_only=True)
            else:
                admission = select_card()
            with admission as (uid, shared):
                start = time.monotonic()
                print(f"Native backend {uid}, shared={shared}", file=log, flush=True)
                status = run_native_command(sim, uid, args.system_dir, log,
                                            secondary or idle_only)
            if shared:
                time.sleep(time.monotonic() - start)
            if status:
                return {"failure": "mesh_or_simulation", "returncode": status}
        drape = json.loads((output / "drape.json").read_text())
        expected_body = json.loads(collider.read_text())["ply_sha256"] if collider else None
        expected_mes = hashlib.sha256(args.body_measurements.read_bytes()).hexdigest() if collider else None
        if drape.get("body_collider_sha256") != expected_body or drape.get("body_measurements_sha256") != expected_mes:
            raise ValueError("Saved drape uses another body")
        if drape.get("invalid_face_metric", {}).get("policy") != face_policy:
            raise ValueError("Saved drape uses a different physical rest metric")
        expected_marks = hashlib.sha256(registration.read_bytes()).hexdigest() if registration is not None else None
        if drape.get("registration_sha256") != expected_marks:
            raise ValueError("Saved drape uses different material registration")
        expected_topology = hashlib.sha256(topology_registration.read_bytes()).hexdigest() if topology_registration else None
        if drape.get("topology_registration_sha256") != expected_topology:
            raise ValueError("Saved drape uses different mesh topology control")
        expected_source = hashlib.sha256(source_drape.read_bytes()).hexdigest() if source_drape is not None else None
        if drape.get("source_drape_sha256") != expected_source or drape.get("continued", False) != continue_drape:
            raise ValueError("Saved drape uses a different source state or continuation mode")
        if reference is None:
            return {"drape": drape}
        distance = subprocess.run(
            [
                sys.executable,
                str(scripts / "compare_drape_surfaces.py"),
                "--candidate",
                drape["final_mesh"],
                "--reference",
                str(reference),
                "--candidate-unit-mm",
                "10",
                "--reference-unit-mm",
                "10",
            ],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=log,
        )
    if distance.returncode:
        return {"drape": drape, "failure": "surface_comparison", "returncode": distance.returncode}
    return {"drape": drape, "distance": json.loads(distance.stdout)}


def run(args):
    ids = args.ids.read_text().splitlines()
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Empty or duplicate selection")
    records = []
    arms = EDIT_ARMS if args.edit_study else ("native", "raw", "model", "length")
    if args.routed_edit_study:
        arms = tuple(f"{method}_{delta}" for method in ROUTED_EDIT_METHODS for delta in (0, 5))
    if getattr(args, "contextual_edit_study", False):
        arms = tuple(f"{method}_{delta}" for method in ("reference", "original", "promotion") for delta in (0, 5))
    if getattr(args, "crossed_response_study", False):
        from cross_native_edit_response import METHODS
        arms = tuple(f"{method}_{delta}" for method in METHODS for delta in (0, 5))
    if getattr(args, "target_panel_study", False):
        from cross_target_panel_bases import MIXED
        arms = tuple(f"{method}_{delta}" for method in MIXED for delta in (0, 5))
    if getattr(args, "broken_gather_study", False):
        arms = tuple(f"{method}_{delta}" for method in ("reference", "generator", "panel") for delta in (0, 5))
    if getattr(args, "repair_support_study", False):
        arms = ("native", "raw", "generator", "named_edges")
        # Run different CAD inputs first. The analysis retains its original roster.
        def same_export(gid):
            sid = gid.split("__")[-1]
            base = args.variants / sid
            name = sid + "_specification.json"
            return (base / "generator" / name).read_bytes() == (base / "named_edges" / name).read_bytes()
        ids = sorted(ids, key=same_export)
    if getattr(args, "contextual_repair_study", False):
        arms = ("native", "raw", "generator", "quieter_peer", "sleeve_half_geometry")
    if getattr(args, "coherent_sleeve_study", False):
        arms = tuple(f"{method}_{delta}" for method in ("reference", "original", "coupled") for delta in (0, 5))
    if getattr(args, "bilateral_scope_study", False):
        from native_bilateral_repairs import ARMS
        arms = ARMS
    if getattr(args, "blind_cap_study", False):
        from native_localized_sleeves import ARMS
        arms = ARMS
    if getattr(args, "blind_cap_repeat", False):
        arms = ("pristine", "raw", "mixture")
    if args.edit_reference_only:
        arms = ("reference_0", "reference_5")
    if args.direct_shape_only:
        arms = ("direct",)
    if args.repeat_selection:
        arms = ("native", "raw", "first", "calibrated")
    for gid in ids:
        batch, body, sid = gid.split("__")
        if body != "default_body":
            raise ValueError("This selection requires the mean_all default body")
        refdir = args.dataset / batch / body / sid
        name = sid + "_specification.json"
        reference = refdir / (sid + "_sim.ply")
        case = args.variants / sid
        known = {}
        for arm in arms:
            spec = refdir / name if arm == "native" else case / arm / name
            data = spec.read_bytes()
            if json.loads(data)["properties"]["units_in_meter"] != 100:
                raise ValueError("Expected centimetre-native GCD inputs")
            signature = hashlib.sha256(data).hexdigest()
            output = args.out / sid / arm
            protocol = {
                "id": gid,
                "arm": arm,
                "spec_sha256": signature,
                "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
            }
            record = output / "result.json"
            if record.exists():
                result = json.loads(record.read_text())
                if result.get("protocol") != protocol:
                    raise ValueError(f"Existing drape inputs differ at {record}")
            else:
                output.mkdir(parents=True, exist_ok=True)
                if signature in known:
                    source = known[signature]
                    result = {**source, "same_geometry_as": source["protocol"]["arm"]}
                else:
                    result = compute(spec, reference, output, args)
                result["protocol"] = protocol
                if arm != "native":
                    result["export"] = json.loads((case / arm / "export.json").read_text())
                with record.open("x") as f:
                    json.dump(result, f, indent=2)
            known.setdefault(signature, result)
            records.append(result)
            print(gid, arm, result.get("failure", "ok"), result.get("same_geometry_as", ""), flush=True)
    (args.out / "summary.json").write_text(json.dumps(records, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ids", "dataset", "variants", "out", "config", "texture", "system-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--edit-study", action="store_true", help="Simulate the paired zero and five mm edit arms")
    mode.add_argument("--routed-edit-study", action="store_true", help="Simulate the initial, routed and reference edits")
    mode.add_argument("--contextual-edit-study", action="store_true", help="Compare a proposed gather with the unchanged graph and program edit")
    mode.add_argument("--crossed-response-study", action="store_true", help="Cross two starting outlines and two finite edit displacements")
    mode.add_argument("--target-panel-study", action="store_true", help="Change the starting outline of the sewn panels or the remaining panels at fixed reference motion")
    mode.add_argument("--broken-gather-study", action="store_true", help="Simulate feasible generator, geometry model and clean reference edits on broken gathers")
    mode.add_argument("--repair-support-study", action="store_true", help="Compare two support masks on a fixed panel displacement with paired raw and native controls")
    mode.add_argument("--contextual-repair-study", action="store_true", help="Simulate motion-selected and same-sleeve gather repairs with matched controls")
    mode.add_argument("--coherent-sleeve-study", action="store_true", help="Compare edited sleeve caps with matched clean-program edits at both requested sizes")
    mode.add_argument("--bilateral-scope-study", action="store_true", help="Compare registered targeted and whole-pattern sleeve repairs against native, pristine and damaged controls")
    mode.add_argument("--blind-cap-study", action="store_true", help="Drape registered automatically localized sleeve repairs")
    mode.add_argument("--blind-cap-repeat", action="store_true", help="Independently repeat pristine, untreated, and localized drapes on the registered six designs")
    admission = parser.add_mutually_exclusive_group()
    admission.add_argument("--idle-card", action="store_true",
                           help="Use an idle card with at least 56 GiB free and monitor free memory during simulation")
    admission.add_argument("--secondary-card", action="store_true",
                        help="Use only cards with 40 to under 48 GiB free at admission, outside predictor eligibility")
    mode.add_argument("--edit-reference-only", action="store_true", help="Repeat just the two clean edit references in a new output directory")
    mode.add_argument("--direct-shape-only", action="store_true", help="Simulate the common geometry-only panel repair once per garment")
    mode.add_argument("--repeat-selection", action="store_true", help="Repeat native, raw, first admissible and calibrated drapes in a fresh directory")
    args = parser.parse_args()
    for key, path in vars(args).items():
        if isinstance(path, Path):
            setattr(args, key, path.resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
