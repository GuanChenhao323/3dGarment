"""Test low-rate source curvature marks after recovering a plain sleeve's sewn length."""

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
from scipy.optimize import brentq, minimize_scalar
from sleeve_curve_witness import MARKS, arc_length, nearest_length_handle
from test_paired_release_grading import score
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save
from test_sleeve_curve_witness import front_caps, set_caps
from test_source_relative_sleeve_substitution import relative

from sewable.core.pattern import load_garmentcode

METHODS = ("keep", "length", "mark", "mark_length", "two_marks")


def encode(values):
    return tuple(int(np.floor(v / 2 + 0.5)) % 8 for v in values)


def decode(packet, values):
    return np.array(
        [
            2 * (s + 8 * np.floor((v / 2 - s) / 8 + 0.5))
            for s, v in zip(packet, values, strict=True)
        ]
    )


def observable(c, chord, m):
    if m == "length":
        return [arc_length(c, chord)]
    return (MARKS @ c[:, 1])[-(2 if m == "two_marks" else 1) :]


def fit(c, chord, m, packet):
    obs = np.asarray(observable(c, chord, m))
    goal = decode(packet, obs)
    result = c.copy()
    if np.all(abs(goal - obs) <= 1.000001):
        return result
    if m == "length":
        result[1, 1] = nearest_length_handle(c, chord, goal[0])
    elif m == "two_marks":
        result[:, 1] += np.linalg.solve(MARKS, goal - obs)
    else:
        b = MARKS[1]
        result[:, 1] += (goal[0] - obs[0]) * b / (b @ b)
        if m == "mark_length":
            axis = np.array([-b[1], b[0]]) / np.linalg.norm(b)
            wanted = arc_length(c, chord)

            def residual(t):
                x = result.copy()
                x[:, 1] += axis * t
                return arc_length(x, chord) - wanted

            limit = 0.35 * chord
            mid = minimize_scalar(residual, bounds=(-limit, limit), method="bounded").x
            candidates = [
                p for p in (-limit, mid, 0.0, limit) if abs(residual(p)) <= 1e-6
            ]
            for lo, hi in ((-limit, mid), (mid, limit)):
                if residual(lo) * residual(hi) < 0:
                    candidates.append(brentq(residual, lo, hi))
            if not candidates:
                return c.copy()
            result[:, 1] += min(candidates, key=abs) * axis
    return result


def archive(pat, arm, method):
    roles = front_caps(pat, arm)
    if not roles or method == "keep":
        return {}
    return {
        side: encode(observable(f.coordinates(pat.edge(ref)), f.chord, method))
        for side, (ref, f) in roles.items()
    }


def correct(doc, arm, method, packet):
    if doc is None or not packet:
        return doc
    pat = load_garmentcode(doc)
    roles = front_caps(pat, arm)
    if not roles:
        return doc
    old = {s: f.coordinates(pat.edge(ref)) for s, (ref, f) in roles.items()}
    new = {s: fit(c, roles[s][1].chord, method, packet[s]) for s, c in old.items()}
    if all(np.array_equal(old[s], new[s]) for s in old):
        return doc
    return set_caps(doc, pat, roles, new)


def case(a, n, c, q):
    f = a.data.joinpath(*c["gid"].split("__"))
    sid = f.name
    src = f / (sid + "_specification.json")
    if (
        digest(src) != c["spec"]
        or digest(f / (sid + "_design_params.yaml")) != c["design"]
    ):
        raise ValueError("Unregistered input")
    src_doc = read(src)
    ref = load_garmentcode(src_doc)
    arm = 10 * load_yaml(f / (sid + "_body_measurements.yaml"))["body"]["arm_length"]
    received = relative(
        src_doc, native_spec(c["gid"], f, None), native_spec(c["gid"], f, q)
    )
    msg = "0" * width(arcs(ref))
    rows = []
    with TemporaryDirectory(dir=a.out) as td:
        w = Path(td)
        for cond, inc in (("intact", src_doc), ("substituted", received)):
            baseline = None
            if inc is not None:
                pp = w / (cond + ".json")
                pp.write_text(json.dumps(inc))
                cp = w / (cond + "_repaired.json")
                repair(pp, msg, arm, cp, consistent=False)
                baseline = read(cp)
            for m in METHODS:
                packet = archive(ref, arm, m)
                doc = correct(baseline, arm, m, packet)
                g = (
                    {"status": "unavailable", "full": 0}
                    if doc is None
                    else score(doc, ref)
                )
                rows.append(
                    dict(
                        rank=n,
                        condition=cond,
                        method=m,
                        extra_bits=3 * sum(map(len, packet.values())),
                        changed=int(doc is not baseline),
                        **g,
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
            "methods": list(METHODS),
            "tick_mm": 2,
            "residue_bits": 3,
            "primary": "plain published substitute; intact as retention control",
        },
    )
    all_rows = []
    for n, h, c, q in roster(a):
        if h != "plain" or (a.rank and n != a.rank):
            continue
        dest = a.out / f"{n:02}.csv"
        if not dest.exists():
            rows = case(a, n, c, q)
            with TemporaryDirectory(dir=a.out) as td:
                tmp = Path(td) / "part.csv"
                save(tmp, rows)
                tmp.replace(dest)
        with dest.open() as f:
            all_rows.extend(csv.DictReader(f))
    if not a.rank and not (a.out / "all.csv").exists():
        save(a.out / "all.csv", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "study", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--rank", type=int)
    run(p.parse_args())
