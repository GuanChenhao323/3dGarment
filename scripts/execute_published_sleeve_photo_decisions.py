"""Execute photograph-only class decisions and source-information controls on the same papers."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive_sleeve_handoff import arcs, width
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from semantic_sleeve_edit import emphasize, pack_class
from sleeve_source_seam_measurements import calibrated_class
from test_published_sleeves_frozen_v2 import interpreted_messages, roster
from test_selective_sleeve_edit import score_cut
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def photos(a, reg):
    study = read(a.probe / "registration.json")
    if study["window"] != digest(a.study / "registration.json") or read(
        a.probe / "features_protocol.json"
    )["registry"] != digest(a.probe / "registration.json"):
        raise ValueError("Different image study")
    with (a.probe / "scores32.csv").open(newline="") as f:
        results = {
            (r["history"], int(r["rank"]), int(r["shuffled"])): bool(int(r["selected"]))
            for r in csv.DictReader(f)
            if r["representation"] == "vision_spatial"
        }
    for n, h, c, _ in reg:
        r = study["test"][h][n - 1]
        if r["gid"] != c["gid"]:
            raise ValueError("Image and paper rosters differ")
    if len(results) != 164:
        raise ValueError("Incomplete photograph decisions")
    return results


def encoded(path, choice):
    try:
        return pack_class(path, choice)
    except ValueError as ex:
        if "do not share a feasible cell" not in str(ex):
            raise
        return None


def execute(inc, src, arm, ref, target, out, correct, vis, null):
    raw = load_garmentcode(read(inc))
    bits = width(arcs(raw))
    ruler = calibrated_class(raw, 0.1)
    # Both image decisions use exactly the same amount estimator as the true class bit.
    bit_schemes = {}
    for v in (False, True):
        bit_schemes[v] = {
            k: m for k, _, m in interpreted_messages([], None, raw, v, bits)
        }
    policies = [
        ("photo", vis, bit_schemes[vis]["bit_received_ratio"]),
        ("permuted_photo", null, bit_schemes[null]["bit_received_ratio"]),
        ("bit_received_ratio", correct, bit_schemes[correct]["bit_received_ratio"]),
        ("bit_midrange", correct, bit_schemes[correct]["bit_midrange"]),
        ("received_ruler", ruler, encoded(inc, ruler)),
        ("archived_class", correct, encoded(src, correct)),
    ]
    input_pass, status = score_cut(inc, ref, True)
    cache = {}
    for method, flag, msg in policies:
        key = (flag, msg)
        if key not in cache:
            if msg is None or len(msg) != bits:
                value = (0, 0, 0, None)
            else:
                with TemporaryDirectory(dir=out) as td:
                    cut, edit = Path(td) / "cut.json", Path(td) / "edit.json"
                    repair(inc, msg, arm, cut, consistent=False)
                    emphasize(cut, arm, edit, flag)
                    value = (
                        1,
                        score_cut(cut, ref, True)[0],
                        score_cut(edit, target, True)[0],
                        int(cut.read_bytes() == inc.read_bytes()),
                    )
            cache[key] = value
        ok, rp, ed, kept = cache[key]
        yield {
            "method": method,
            "selected": int(flag),
            "correct": int(flag == correct),
            "supported": ok,
            "input_pass": input_pass,
            "input_status": status,
            "repair": rp,
            "edit": ed,
            "joint": rp * ed,
            "kept": kept,
        }


def run(a):
    proto = read(a.frozen / "protocol.json")
    reg = list(roster(a))
    if proto["source"] != digest(a.study / "registration.json"):
        raise ValueError("Changed paper cohort")
    classes = photos(a, reg)
    cases = {
        (r["rank"], r["history"], r["condition"]): r for r in proto["cases"].values()
    }
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "photo": digest(a.probe / "scores32.csv"),
            "image_protocol": digest(a.probe / "features_protocol.json"),
            "paper": digest(a.frozen / "protocol.json"),
            "code": digest(Path(__file__)),
        },
    )
    rows = []
    for n, h, c, _ in reg:
        if n > a.ranks:
            continue
        f = a.dataset.joinpath(*c["gid"].split("__"))
        src = f / (f.name + "_specification.json")
        if digest(src) != c["spec"]:
            raise ValueError("Different released source")
        arm = (
            10
            * load_yaml(f / (f.name + "_body_measurements.yaml"))["body"]["arm_length"]
        )
        ref = load_garmentcode(read(src))
        target = (
            load_garmentcode(native_spec(c["gid"], f, min(1.2, c["truth"] + 0.05)))
            if h == "gather"
            else ref
        )
        for cond in ("intact", "substituted"):
            r = cases[n, h, cond]
            inc = Path(r["receipt"])
            if r["paper_digest"] != digest(inc):
                raise ValueError("Different receipt")
            rows.extend(
                dict(rank=n, history=h, condition=cond, **v)
                for v in execute(
                    inc,
                    src,
                    arm,
                    ref,
                    target,
                    a.out,
                    h == "gather",
                    classes[h, n, 0],
                    classes[h, n, 1],
                )
            )
    if len(rows) != 24 * a.ranks:
        raise ValueError("Incomplete downstream results")
    save(a.out / f"scores{a.ranks}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "frozen", "probe", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--ranks", choices=(1, 41), type=int, default=41)
    run(p.parse_args())
