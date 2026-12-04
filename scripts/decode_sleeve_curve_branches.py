"""Recover a stored cubic branch from a shared receipt; separately test rounded and exact geometric side information."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from scipy.optimize import brentq, minimize_scalar
from sleeve_curve_witness import MARKS, arc_length
from test_equal_mark_cap_branches import other_root, simple
from test_external_sleeve_length_handoffs import lengthen, measurements
from test_length_preserving_sleeve_marks import decode, encode
from test_paired_release_grading import score
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save
from test_sleeve_curve_witness import front_caps, set_caps

from sewable.core.pattern import load_garmentcode

B = MARKS[1]
AXIS = np.array([-B[1], B[0]]) / np.linalg.norm(B)
METHODS = (
    "keep",
    "always_lower",
    "shared_bit",
    "two_bits",
    "rounded_only",
    "shared_rounded",
    "shared_exact",
)


BASE_DAMAGE = {"on_branch": 0, "perturbed": 0.02}
MARK_DAMAGE = {**BASE_DAMAGE, "minus_six": -0.06, "plus_six": 0.06}
# method: (shared right-side readings, branch prealignment)
MARK_METHODS = {
    "right_marks": (True, False),
    "right_marks_bit": (True, True),
    "both_marks": (False, False),
    "both_marks_bit": (False, True),
}
COMPARISONS = ("keep", "shared_bit", "shared_right_rounded", *MARK_METHODS)


CONTROL_METHODS = {
    "right_controls_2mm": (2, False),
    "right_controls_2mm_bit": (2, True),
    "right_controls_6mm": (6, False),
    "right_controls_6mm_bit": (6, True),
}
CONTROL_COMPARISONS = (
    "keep",
    "shared_bit",
    "right_marks",
    "right_marks_bit",
    *CONTROL_METHODS,
)


def readings(c, chord):
    return np.array([arc_length(c, chord), float(B @ c[:, 1])])


def branch(c, chord):
    delta = np.zeros_like(c)
    delta[:, 1] = 1e-4 * AXIS
    return int(arc_length(c + delta, chord) > arc_length(c - delta, chord))


def roots(c, chord, values):
    length, mark = values
    offset = mark * B / (B @ B)

    def coordinates(u):
        x = c.copy()
        x[:, 1] = offset + u * AXIS
        return x

    def residual(u):
        return arc_length(coordinates(u), chord) - length

    limit = 2 * chord
    mid = minimize_scalar(residual, method="bounded", bounds=(-limit, limit)).x
    if residual(mid) > 1e-8:
        return {}
    if abs(residual(mid)) <= 1e-8:
        return {0: coordinates(mid), 1: coordinates(mid)}
    out = {}
    for k, (a, b) in enumerate(((-limit, mid), (mid, limit))):
        if residual(a) * residual(b) <= 0:
            out[k] = coordinates(brentq(residual, a, b))
    return out


def message(pat, roles, method):
    coords = {s: f.coordinates(pat.edge(k)) for s, (k, f) in roles.items()}
    if method == "keep":
        return {}, {}, 0
    if method in MARK_METHODS or method in CONTROL_METHODS:
        if method in CONTROL_METHODS:
            tick, aligned = CONTROL_METHODS[method]
            shared = True
            marks = {s: encode(2 * cc[:, 1] / tick) for s, cc in coords.items()}
        else:
            shared, aligned = MARK_METHODS[method]
            marks = {s: encode(MARKS @ cc[:, 1]) for s, cc in coords.items()}
        bits = {}
        if aligned:
            sign = branch(coords["right"], roles["right"][1].chord)
            bits = {s: sign for s in roles}
        if shared:
            marks = {s: marks["right"] for s in roles}
        return bits, marks, (6 if shared else 12) + int(aligned)
    bits = {}
    if method == "always_lower":
        bits = {s: 0 for s in roles}
    if method.startswith("shared"):
        _ref, f = roles["right"]
        b = branch(coords["right"], f.chord)
        bits = {s: b for s in roles}
    if method == "two_bits":
        bits = {s: branch(coords[s], f.chord) for s, (ref, f) in roles.items()}
    obs = {}
    if method in (
        "rounded_only",
        "shared_rounded",
        "shared_right_rounded",
        "shared_exact",
    ):
        obs = {s: readings(coords[s], f.chord) for s, (ref, f) in roles.items()}
        if method != "shared_exact":
            obs = {s: encode(x) for s, x in obs.items()}
    if method == "shared_right_rounded":
        obs = {s: obs["right"] for s in roles}
    rate = {
        "shared_right_rounded": 7,
        "always_lower": 0,
        "shared_bit": 1,
        "two_bits": 2,
        "rounded_only": 12,
        "shared_rounded": 13,
        "shared_exact": None,
    }
    return bits, obs, rate[method]


def recover(doc, arm, method, bits, obs):
    if method == "keep":
        return doc
    pat = load_garmentcode(doc)
    roles = front_caps(pat, arm)
    result = {}
    for s, (k, f) in roles.items():
        c = f.coordinates(pat.edge(k))
        if method in MARK_METHODS or method in CONTROL_METHODS:
            if s in bits and branch(c, f.chord) != bits[s]:
                candidates = roots(c, f.chord, readings(c, f.chord))
                if bits[s] not in candidates:
                    return None
                c = candidates[bits[s]]
            if method in CONTROL_METHODS:
                tick, _ = CONTROL_METHODS[method]
                current = c[:, 1] * (2 / tick)
                delta = decode(obs[s], current) - current
                delta[abs(delta) <= 1.000001] = 0
                c[:, 1] += delta * (tick / 2)
                result[s] = c
                continue
            raw_marks = MARKS @ c[:, 1]
            delta = decode(obs[s], raw_marks) - raw_marks
            delta[abs(delta) <= 1.000001] = 0
            c[:, 1] += np.linalg.solve(MARKS, delta)
            result[s] = c
            continue
        raw = readings(c, f.chord)
        values = raw
        if s in obs:
            if method == "shared_exact":
                values = obs[s]
            else:
                decoded = decode(obs[s], raw)
                values = np.where(abs(decoded - raw) <= 1.000001, raw, decoded)
        if np.max(abs(values - raw)) < 1e-8 and (
            s not in bits or bits[s] == branch(c, f.chord)
        ):
            result[s] = c
            continue
        candidates = roots(c, f.chord, values)
        if not candidates or (s in bits and bits[s] not in candidates):
            return None
        result[s] = (
            candidates[bits[s]]
            if s in bits
            else min(candidates.values(), key=lambda x: np.linalg.norm(x - c))
        )
    return set_caps(doc, pat, roles, result)


def case(a, n, c, methods, damages):
    folder = a.data.joinpath(*c["gid"].split("__"))
    sid = folder.name
    sp = folder / (sid + "_specification.json")
    if digest(sp) != c["spec"]:
        raise ValueError("Changed source")
    src = read(sp)
    pat = load_garmentcode(src)
    arm = (
        10 * load_yaml(folder / (sid + "_body_measurements.yaml"))["body"]["arm_length"]
    )
    roles = front_caps(pat, arm)
    changes = (
        {
            s: other_root(f.coordinates(pat.edge(k)), f.chord)
            for s, (k, f) in roles.items()
        }
        if roles
        else {}
    )
    alt = (
        set_caps(src, pat, roles, changes)
        if changes and all(v is not None for v in changes.values())
        else None
    )
    docs = {"original": src, "alternate": alt}
    eligible = alt is not None and all(
        simple(load_garmentcode(x).panels[k[0]])
        for x in docs.values()
        for k, _ in roles.values()
    )
    rows = []
    outcomes = {}
    for h, source in docs.items():
        targets = None
        if eligible:
            orig = load_garmentcode(source)
            truth_roles = front_caps(orig, arm)
            desired = measurements(orig, arm)["right_sleeve_f"][0] + 20
            target_edit = lengthen(source, arm, desired, "fraction")
            targets = orig, load_garmentcode(target_edit)
        for receiver, incoming in docs.items():
            for damage, magnitude in damages.items():
                doc = incoming
                if eligible and magnitude:
                    raw = load_garmentcode(incoming)
                    rr = front_caps(raw, arm)
                    shift = {}
                    for side, (k, f) in rr.items():
                        ct = f.coordinates(raw.edge(k))
                        ct[1, 1] += magnitude * f.chord
                        shift[side] = ct
                    doc = set_caps(incoming, raw, rr, shift)
                for m in methods:
                    fixed = None
                    rate = None
                    if eligible:
                        bits, obs, rate = message(orig, truth_roles, m)
                        fixed = recover(doc, arm, m, bits, obs)
                    rp = ep = 0
                    error = None
                    if fixed is not None:
                        key = (
                            h,
                            hashlib.sha256(
                                json.dumps(fixed, sort_keys=True).encode()
                            ).digest(),
                        )
                        if key not in outcomes:
                            a0 = score(fixed, targets[0])
                            reach = measurements(load_garmentcode(fixed), arm)[
                                "right_sleeve_f"
                            ][0]
                            edited = lengthen(fixed, arm, reach + 20, "fraction")
                            a1 = score(edited, targets[1])
                            outcomes[key] = (a0["full"], a1["full"], a0["sleeve_mm"])
                        rp, ep, error = outcomes[key]
                    rows.append(
                        {
                            "rank": n,
                            "history": h,
                            "receipt": receiver,
                            "damage": damage,
                            "method": m,
                            "eligible": int(eligible),
                            "decoded": int(fixed is not None),
                            "bits": rate,
                            "repair": rp,
                            "edit": ep,
                            "joint": rp * ep,
                            "contour_upper_mm": error,
                        }
                    )
    return rows


def run(a):
    methods = COMPARISONS if a.mark_comparison else METHODS
    if a.control_comparison:
        methods = CONTROL_COMPARISONS
    damages = MARK_DAMAGE if a.control_comparison or a.mark_comparison else BASE_DAMAGE
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "registry": digest(a.study / "registration.json"),
            "methods": list(methods),
            "cap_control_perturbations": damages,
            "wrist_edit_mm": 20,
        },
    )
    rows = []
    for n, h, c, _ in roster(a):
        if h != "plain":
            continue
        p = a.out / f"{n:02}.csv"
        if not p.exists():
            result = case(a, n, c, methods, damages)
            with TemporaryDirectory(dir=a.out) as td:
                tmp = Path(td) / "one.csv"
                save(tmp, result)
                tmp.replace(p)
        with p.open() as f:
            rows.extend(csv.DictReader(f))
    if not (a.out / "all.csv").exists():
        save(a.out / "all.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "study", "out"):
        p.add_argument(k, type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--mark-comparison", action="store_true")
    group.add_argument("--control-comparison", action="store_true")
    run(p.parse_args())
