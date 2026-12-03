"""Transfer the four-donor visual direction and its original readout to 12 unseen designs."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from learn_paired_sleeve_image_direction import (
    features,
    load_vision,
    save_scores,
    score_bank,
)
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_transverse_sleeve_tape import passes_cut

from sewable.core.pattern import load_garmentcode

TAGS = ("plain0", "gather0", "keep1", "repair1")


def main(a):
    prior = read(a.prior / "protocol.json")
    original = read(a.base / "protocol.json")
    if prior["study"] != digest(a.base / "protocol.json") or prior[
        "controls"
    ] != digest(a.controls):
        raise ValueError("Original test inputs changed")
    donors = prior["donors"]
    old = {r["gid"]: r for r in original["cases"].values()}
    scores = read(a.root / "images/summary.json")
    target = {
        gid: {"block": "external", "rank": i} for i, gid in enumerate(sorted(scores), 1)
    }
    if len(donors) != 4 or len(target) != 12 or set(target) & (set(donors) | set(old)):
        raise ValueError("External design overlap or wrong roster")
    rp = read(a.root / "images/protocol.json")
    if any(
        digest(a.root / sub / "summary.json") != rp[k]
        for sub, k in (("references", "reference"), ("candidates", "candidate"))
    ):
        raise ValueError("Wrong rendered bank")
    bank = {}
    for idx, gid in enumerate(donors + list(old)):
        for tag in TAGS:
            with np.load(a.prior / f"feature_{idx}_{tag}.npz") as vals:
                bank[gid, tag] = {k: vals[k] for k in vals.files}
    with a.controls.open(newline="") as f:
        oldctrl = {
            (r["block"], int(r["rank"]), r["history"], r["method"]): r
            for r in csv.DictReader(f)
            if r["method"] in ("keep", "repair")
        }
    check = score_bank(bank, donors, old, oldctrl)
    with (a.prior / "scores.csv").open(newline="") as f:
        saved = list(csv.DictReader(f))
    for r, s in zip(check, saved, strict=True):
        if (
            any(str(v) != s[k] for k, v in r.items() if k != "score")
            or abs(r["score"] - float(s["score"])) > 1e-9
        ):
            raise ValueError("Original decisions failed replay")
    model, processor, checksum = load_vision(a.model)
    if (
        checksum != prior["vision_SHA256"]
        or digest(a.model / "preprocessor_config.json") != prior["processor_config"]
    ):
        raise ValueError("Vision network changed")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "prior": digest(a.prior / "protocol.json"),
            "old_scores": digest(a.prior / "scores.csv"),
            "target": digest(a.root / "images/summary.json"),
            "render": digest(a.root / "images/protocol.json"),
            "donors": donors,
        },
    )
    ctrl = {}
    for gid, rec in target.items():
        sid = gid.split("__")[-1]
        folder = a.dataset.joinpath(*gid.split("__"))
        name = sid + "_specification.json"
        for tag in TAGS:
            photo = a.root / "images" / sid / (tag + ".png")
            kind = tag[:-1]
            rep = int(tag[-1])
            output = a.root / ("references" if rep == 0 else "candidates") / sid / kind
            trial = read(output / str(rep) / "result.json")
            if (
                trial["protocol"]["id"] != gid
                or trial["protocol"]["spec_sha256"] != digest(output / name)
                or digest(photo) != scores[gid]["renders"][tag]["image"]
                or digest(Path(trial["drape"]["final_mesh"]))
                != scores[gid]["renders"][tag]["mesh"]
            ):
                raise ValueError("Registered test simulation or image changed")
            dest = a.out / f"feature_{rec['rank']}_{tag}.npz"
            if not dest.exists():
                vec = features(photo, model, processor)
                with TemporaryDirectory(dir=a.out) as td:
                    f = Path(td) / "feature.npz"
                    np.savez_compressed(f, **vec)
                    f.replace(dest)
            with np.load(dest) as vals:
                bank[gid, tag] = {k: vals[k] for k in vals.files}
        arm = (
            10
            * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
                "body"
            ]["arm_length"]
        )
        keep = a.root / "candidates" / sid / "keep" / name
        with TemporaryDirectory(dir=a.out) as td:
            restore = Path(td) / "restore.json"
            edit_file(keep, restore, arm, 1.0, absolute=True, program_bounds=True)
            for history, q in (("plain", 1.0), ("gather", 1.2)):
                target_path = a.root / "references" / sid / history / name
                actual = load_garmentcode(
                    registered_spec(target_path, native_spec(gid, folder, q))
                )
                edited = load_garmentcode(native_spec(gid, folder, 1.1 * q))
                for action, cut in (("repair", restore), ("keep", keep)):
                    nxt = Path(td) / f"{history}_{action}.json"
                    edit_file(cut, nxt, arm, 1.1)
                    first = passes_cut(read(cut), actual)
                    second = passes_cut(read(nxt), edited)
                    ctrl["external", rec["rank"], history, action] = {
                        "repair": first,
                        "edit": second,
                        "joint": first * second,
                    }
    rows = score_bank(bank, donors, target, ctrl)
    save_scores(a.out / "scores.csv", rows)
    save_scores(
        a.out / "controls.csv",
        [
            dict(rank=n, history=h, action=k, **val)
            for (_, n, h, k), val in ctrl.items()
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "base", "controls", "root", "dataset", "model", "out"):
        p.add_argument(name, type=Path)
    main(p.parse_args())
