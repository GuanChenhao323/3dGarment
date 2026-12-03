"""Repeat the binary handoff on the very first unseen design with its unaltered natural gather amount."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import warp
import yaml
from adaptive_sleeve_handoff import continue_edit, pack, restore
from drape_adaptive_sleeve_handoff import curves
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair as repair_with_floor
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_released_routed_seams import curve_distance
from semantic_sleeve_edit import emphasize, pack_class
from test_shared_sleeve_reach_families import save
from test_transverse_sleeve_tape import passes_cut

from sewable.core.pattern import load_garmentcode


def run(a):
    reg = a.study / "registration.json"
    roster = read(reg)
    if roster["start_after"] != 2467 or not roster["cases"]:
        raise ValueError("Expected independent calibration roster")
    c = roster["cases"][0]
    gid = c["gid"]
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    src = folder / (sid + "_specification.json")
    design = folder / (sid + "_design_params.yaml")
    if (digest(src), digest(design)) != (c["spec"], c["design"]):
        raise ValueError("Registered design changed")
    past = read(a.archive / "cpu_rank2_edited/protocol.json")
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    lib = Path(warp.__file__).resolve().parent / "bin"
    for path, key in [
        (sim, "native"),
        (lib / "warp.so", "warp_core"),
        (lib / "warp-clang.so", "cpu_compiler"),
        (a.config, "config"),
        (a.texture, "texture"),
    ]:
        if digest(path) != past[key]:
            raise ValueError("Different solver or nominal material")
    template = Path(read(a.system / "system.json")["bodies_default_path"])
    body = yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
        "body"
    ]
    default = yaml.safe_load((template / "mean_all.yaml").read_text())["body"]
    if any(
        body[k] != default[k]
        for k in ("height", "arm_length", "arm_pose_angle", "wrist", "waist")
    ):
        raise ValueError("Registered default body does not match the solver avatar")
    a.resolution = yaml.safe_load(a.config.read_text())["sim"]["config"][
        "resolution_scale"
    ]
    a.out.mkdir(exist_ok=True, parents=True)
    arm = 10 * body["arm_length"]
    inputs = {}
    symbols = {}
    cuts = {}
    info = {}

    def output(label):
        folder = a.out / label
        folder.mkdir(exist_ok=True)
        return folder / (sid + "_specification.json")

    selective = a.selective_from is not None
    if selective:
        previous = read(a.selective_from / "protocol.json")
        if previous["cohort"] != digest(reg) or previous["rank"] != 1:
            raise ValueError(
                "Expected the earlier numerical edit on exactly this design"
            )
    for h, q in [("plain", 1.0), ("gather", c["truth"])]:
        inputs[h] = output(h + "_source")
        source = native_spec(gid, folder, q)
        if selective:
            prior = a.selective_from / (h + "_source") / (sid + "_specification.json")
            source = registered_spec(prior, source)
        registered_spec(inputs[h], source, create=True)
        target = output(h + "_target")
        if selective:
            edited = (
                read(inputs[h])
                if h == "plain"
                else native_spec(gid, folder, min(1.2, q + 0.05))
            )
        else:
            edited = native_spec(gid, folder, q * 1.1)
        registered_spec(target, edited, create=True)
        cuts[h + "_target"] = target
        symbols[h] = pack(inputs[h])
    codes = {"old": symbols}
    if selective:
        codes["declared"] = {h: pack_class(p, h == "gather") for h, p in inputs.items()}
    for method, messages in codes.items():
        for view, inc in inputs.items():
            for h, msg in messages.items():
                label = view + "_as_" + h
                if selective:
                    label = method + "_" + label
                dest = output(label)
                with TemporaryDirectory(dir=a.out) as td:
                    first = Path(td) / "first.json"
                    last = Path(td) / "last.json"
                    if selective:
                        repair_with_floor(
                            inc, msg, arm, first, consistent=method == "old"
                        )
                        emphasize(first, arm, last, bool(int(msg, 2)))
                    else:
                        restore(inc, msg, arm, first)
                        continue_edit(first, arm, last)
                    if dest.exists() and dest.read_bytes() != last.read_bytes():
                        raise ValueError("Persisted edit changed")
                    if not dest.exists():
                        dest.write_bytes(last.read_bytes())
                    info[label] = {
                        "method": method,
                        "receipt": view,
                        "history": h,
                        "repair": passes_cut(
                            read(first), load_garmentcode(read(inputs[h]))
                        ),
                        "edit": passes_cut(
                            read(last), load_garmentcode(read(cuts[h + "_target"]))
                        ),
                    }
                cuts[label] = dest
    aliases = {}
    unique = {}
    for label, path in cuts.items():
        key = hashlib.sha256(
            json.dumps(read(path), separators=(",", ":")).encode()
        ).hexdigest()
        aliases[label] = unique.setdefault(key, label)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(reg),
            "rank": 1,
            "native_q": c["truth"],
            "symbols": symbols,
            "codebooks": codes,
            "selective_from": digest(a.selective_from / "protocol.json")
            if selective
            else None,
            "semantic_editor": digest(
                Path(__file__).with_name("semantic_sleeve_edit.py")
            )
            if selective
            else None,
            "source": digest(Path(__file__)),
            "solver": digest(sim),
            "config": digest(a.config),
            "body": digest(template / "mean_all.obj"),
            "handoff": digest(Path(__file__).with_name("adaptive_sleeve_handoff.py")),
            "aliases": aliases,
            "flat": info,
            "inputs": {k: digest(p) for k, p in cuts.items()},
        },
    )
    if a.prepare_only:
        return
    states = {
        (k, i): curves(cuts[k], i, a, sim, False)
        for k in unique.values()
        for i in (0, 1)
    }

    def pair(k, j, i):
        left, ql = states[aliases[k], i]
        right, qr = states[aliases[j], 1 - i]
        ok = all(
            q and q["static"] and q["self_collisions"] == q["body_collisions"] == 0
            for q in (ql, qr)
        )
        value = (
            None
            if left is None or right is None
            else float(
                np.mean([curve_distance(left[name], right[name]) for name in left])
            )
        )
        return int(ok), value

    rows = []
    for label, flat in info.items():
        view, h, method = flat["receipt"], flat["history"], flat["method"]
        for i in (0, 1):
            for t in inputs:
                quality, dist = pair(label, t + "_target", i)
                qr, rr = pair(t + "_target", t + "_target", i)
                qs, sep = pair("plain_target", "gather_target", i)
                rows.append(
                    {
                        "method": method,
                        "receipt": view,
                        "history": h,
                        "target": t,
                        "start": i,
                        "same_message": int(
                            codes[method]["plain"] == codes[method]["gather"]
                        ),
                        "flat_repair": flat["repair"],
                        "flat_edit": flat["edit"],
                        "quality": quality,
                        "cap_distance_mm": dist,
                        "reference_repeat_mm": rr,
                        "reference_repeat_quality": qr,
                        "native_separation_mm": sep,
                        "native_separation_quality": qs,
                    }
                )
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "archive", "system", "config", "texture", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument(
        "--selective-from",
        type=Path,
        help="Use the registered sources of the numeric pilot for the author-conditional +0.05 request",
    )
    run(p.parse_args())
