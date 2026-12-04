"""Compare curve and post-repair reach measurements at matched rates on plain sleeves."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from adaptive_sleeve_handoff import arcs, width
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from test_external_sleeve_length_handoffs import lengthen, measurements
from test_length_preserving_sleeve_marks import archive, correct
from test_paired_release_grading import score
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save
from test_source_relative_sleeve_substitution import relative

from sewable.core.pattern import load_garmentcode


def missing_reach(doc, arm):
    return doc is not None and measurements(load_garmentcode(doc), arm) is None


def reach_code(ref, arm):
    dims = measurements(ref, arm)
    return int(np.floor(dims["right_sleeve_f"][0] / 2 + 0.5)) % 64 if dims else None


def shift(doc, arm, code, fixed):
    if doc is None or code is None:
        return doc
    dims = measurements(load_garmentcode(doc), arm)
    if not dims:
        return doc
    observed = dims["right_sleeve_f"][0]
    decoded = 2 * (code + 64 * np.floor((observed / 2 - code) / 64 + 0.5))
    if abs(decoded - observed) <= 1.000001:
        return doc
    return lengthen(doc, arm, decoded, "fraction", fixed_wrist=fixed)


def case(a, n, c, q):
    folder = a.data.joinpath(*c["gid"].split("__"))
    sid = folder.name
    sp = folder / (sid + "_specification.json")
    if (
        digest(sp) != c["spec"]
        or digest(folder / (sid + "_design_params.yaml")) != c["design"]
    ):
        raise ValueError("Changed original")
    source = read(sp)
    ref = load_garmentcode(source)
    arm = (
        10 * load_yaml(folder / (sid + "_body_measurements.yaml"))["body"]["arm_length"]
    )
    base = native_spec(c["gid"], folder, None)
    check = relative(source, base, native_spec(c["gid"], folder, 1.2))
    use_reach_at_source = missing_reach(check, arm)
    received = relative(source, base, native_spec(c["gid"], folder, q))
    shape = archive(ref, arm, "mark_length")
    reach = reach_code(ref, arm)
    rows = []
    with TemporaryDirectory(dir=a.out) as td:
        w = Path(td)
        for condition, inc in (("intact", source), ("substituted", received)):
            fixed = None
            if inc is not None:
                path = w / (condition + ".json")
                path.write_text(json.dumps(inc))
                cut = w / (condition + "_cut.json")
                repair(path, "0" * width(arcs(ref)), arm, cut, consistent=False)
                fixed = read(cut)
            use_reach = missing_reach(inc, arm)
            curve = correct(fixed, arm, "mark_length", shape)
            r = shift(fixed, arm, reach, True)
            loose = shift(fixed, arm, reach, False)
            both = correct(r, arm, "mark_length", shape)
            curve_bits = sum(map(len, shape.values())) * 3
            reach_bits = 6 if reach is not None else 0
            variants = (
                ("keep", fixed, 0, 0),
                ("curve", curve, curve_bits, 0),
                ("reach_wrist_fixed", r, reach_bits, 0),
                ("reach_wrist_moves", loose, reach_bits, 0),
                (
                    "source_choice",
                    r if use_reach_at_source else curve,
                    1 + (reach_bits if use_reach_at_source else curve_bits),
                    0,
                ),
                (
                    "receiver_choice",
                    r if use_reach else curve,
                    reach_bits if use_reach else curve_bits,
                    1,
                ),
                ("both", both, reach_bits + curve_bits, 0),
            )
            cache = {}
            for method, result, bits, request_bits in variants:
                k = id(result)
                if k not in cache:
                    cache[k] = (
                        {"status": "unavailable", "full": 0}
                        if result is None
                        else score(result, ref)
                    )
                rows.append(
                    dict(
                        rank=n,
                        condition=condition,
                        method=method,
                        source_bits=bits,
                        request_bits=request_bits,
                        calibration_requests_reach=int(use_reach_at_source),
                        received_requests_reach=int(use_reach),
                        applied=int(result is not fixed),
                        **cache[k],
                    )
                )
    return rows


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "registry": digest(a.study / "registration.json"),
            "code": digest(Path(__file__)),
            "measurement_code": digest(
                Path(__file__).with_name("test_length_preserving_sleeve_marks.py")
            ),
            "calibration_q": 1.2,
        },
    )
    out = []
    for n, h, c, q in roster(a):
        if h != "plain":
            continue
        path = a.out / f"{n:02}.csv"
        if not path.exists():
            rows = case(a, n, c, q)
            with TemporaryDirectory(dir=a.out) as td:
                tmp = Path(td) / "one.csv"
                save(tmp, rows)
                tmp.replace(path)
        with path.open() as f:
            out.extend(csv.DictReader(f))
    if not (a.out / "all.csv").exists():
        save(a.out / "all.csv", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "study", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
