"""Follow a real encoded sleeve through saved CAD, a 10% edit and two independent full-garment drapes."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import warp
import yaml
from adaptive_sleeve_handoff import continue_edit, pack, restore
from drape_transverse_sleeve_repair import read_seams
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_released_routed_seams import curve_distance
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import passes_cut

from sewable.core.pattern import load_garmentcode


def identical(a, b):
    # Preserve panel, edge and stitch enumeration used by the mesher.
    return json.dumps(read(a), separators=(",", ":")) == json.dumps(
        read(b), separators=(",", ":")
    )


def curves(path, start, a, sim, old, reader=read_seams):
    dest = path.parent / str(start)
    report = dest / "drape.json"
    if not report.exists():
        if old:
            raise ValueError("Registered reference missing")
        dest.mkdir(parents=True, exist_ok=True)
        fail = dest / "failure.json"
        if fail.exists():
            return None, None
        with (dest / "solver.log").open("a") as log:
            ret = subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(sim),
                    "--cpu",
                    "--spec",
                    str(path),
                    "--out",
                    str(dest),
                    "--config",
                    str(a.config),
                    "--texture",
                    str(a.texture),
                ],
                check=False,
                cwd=a.system,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
                stdout=log,
                stderr=subprocess.STDOUT,
            ).returncode
        if ret:
            record_json(
                fail, {"returncode": ret, "solver_log": digest(dest / "solver.log")}
            )
            return None, None
    d = read(report)
    mesh = Path(d["final_mesh"])
    if (
        d["backend"] != "cpu"
        or not d["independent_previous_frame"]
        or not mesh.resolve().is_relative_to(dest.resolve())
    ):
        raise ValueError("Unregistered simulation output")
    marker = dest / "registered.json"
    quality = {
        k: d[k]
        for k in ("frame", "static", "self_collisions", "body_collisions", "elapsed_s")
    }
    stamp = {**quality, "mesh": digest(mesh)}
    if old and (not marker.exists() or read(marker) != stamp):
        raise ValueError("Archived final state changed")
    if not old:
        record_json(marker, stamp)
    with TemporaryDirectory(dir=a.out) as td:
        tr = reader(read(path), mesh, a.resolution, Path(td))
    if len(tr) != 4:
        raise ValueError("Lost the four right/left front/back cap tracks")
    return tr, quality


def run(a):
    old = a.archive / "cpu_rank2_edited"
    cfg = read(old / "protocol.json")
    pilot = a.archive / "transverse_drape_rank2/protocol.json"
    pp = read(pilot)
    previous = a.archive / "transverse_cpu_rank2_snapshots"
    if (
        cfg["previous"] != digest(previous / "protocol.json")
        or read(previous / "protocol.json")["queued"] != digest(pilot)
        or pp["rank"] != 2
        or cfg["multiplier"] != 1.1
    ):
        raise ValueError("Expected registered paired CPU garment")
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    lib = Path(warp.__file__).resolve().parent / "bin"
    if any(
        digest(p) != value
        for p, value in (
            (sim, cfg["native"]),
            (lib / "warp.so", cfg["warp_core"]),
            (lib / "warp-clang.so", cfg["cpu_compiler"]),
            (a.config, cfg["config"]),
            (a.texture, cfg["texture"]),
            (a.system / "system.json", pp["system"]),
        )
    ):
        raise ValueError("Native solver or mounting assets changed")
    gid = pp["id"]
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    name = sid + "_specification.json"
    a.resolution = yaml.safe_load(a.config.read_text())["sim"]["config"][
        "resolution_scale"
    ]
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    a.out.mkdir(exist_ok=True, parents=True)
    past = {k: old / k / name for k in cfg["inputs"]}
    if any(digest(p) != cfg["inputs"][k] for k, p in past.items()):
        raise ValueError("Old cut changed")
    paths = {}
    sources = {}
    symbols = {}
    ready = {}
    for h, q in (("plain", 1.0), ("gather", 1.2)):
        path = a.root / "references" / sid / h / name
        registered_spec(path, native_spec(gid, folder, q))
        if digest(path) != read(previous / "protocol.json")["specs"][h]:
            raise ValueError("Changed received cut")
        registered_spec(past[h + "_target"], native_spec(gid, folder, 1.1 * q))
        sources[h] = path
        symbols[h] = pack(path)
    rows = []
    for receipt, inc in sources.items():
        for h, msg in symbols.items():
            label = receipt + "_as_" + h
            dest = a.out / label
            dest.mkdir(exist_ok=True)
            path = dest / name
            with TemporaryDirectory(dir=dest) as td:
                cut = Path(td) / "cut.json"
                nxt = Path(td) / "next.json"
                action = restore(inc, msg, arm, cut)
                segments = continue_edit(cut, arm, nxt)
                if path.exists():
                    if not identical(path, nxt):
                        raise ValueError("Changed decoded geometry")
                else:
                    path.write_bytes(nxt.read_bytes())
                first = passes_cut(read(cut), load_garmentcode(read(sources[h])))
                second = passes_cut(
                    read(nxt), load_garmentcode(read(past[h + "_target"]))
                )
            match = next((k for k, f in past.items() if identical(f, path)), None)
            paths[label] = past[match] if match else path
            ready[label] = {
                "action_q": action,
                "symbol": msg,
                "reused": match,
                "edited": digest(path),
                "repair": first,
                "edit": second,
                "changed_segments": segments,
            }
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "handoff": digest(Path(__file__).with_name("adaptive_sleeve_handoff.py")),
            "old": digest(old / "protocol.json"),
            "choices": ready,
            "two_repeats": True,
        },
    )
    if a.prepare_only:
        return
    paths.update({h + "_target": past[h + "_target"] for h in sources})
    states = {}
    for path in dict.fromkeys(paths.values()):
        for i in (0, 1):
            states[path, i] = curves(path, i, a, sim, path in past.values())
    for label, meta in ready.items():
        receipt, h = label.split("_as_")
        for i in (0, 1):
            candidate, quality = states[paths[label], i]
            for target in sources:
                refpath = paths[target + "_target"]
                ref, check = states[refpath, 1 - i]
                again, _ = states[refpath, i]

                def error(x, y):
                    if x is None or y is None:
                        return None
                    if x.keys() != y.keys():
                        raise ValueError("Different cap correspondences")
                    return float(np.mean([curve_distance(x[k], y[k]) for k in x]))

                valid = bool(
                    quality
                    and check
                    and all(
                        v["static"]
                        and not v["self_collisions"]
                        and not v["body_collisions"]
                        for v in (quality, check)
                    )
                )
                rows.append(
                    {
                        "receipt": receipt,
                        "history": h,
                        "target": target,
                        "start": i,
                        "bits": len(meta["symbol"]),
                        "reused": meta["reused"] or "new",
                        "flat_repair": meta["repair"],
                        "flat_edit": meta["edit"],
                        "quality": int(valid),
                        "cap_distance_mm": error(candidate, ref),
                        "reference_repeat_mm": error(again, ref),
                    }
                )
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dataset", "system", "config", "texture", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
