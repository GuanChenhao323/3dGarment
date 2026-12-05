"""Cross the source edition, receipt edition, intended side and private sleeve length."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from assets.garment_programs import sleeves
from bound_ambiguous_native_histories import placed_separation
from derive_native_length_plateau import SLEEVE_SOURCE, compatible_interval
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from infer_received_sleeve_length import fit_length
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_personalized_length_collision import canonical
from register_paired_sleeve_bodies import load_yaml
from test_ambiguous_native_handoff import SIDES, ratio, score
from test_personalized_ambiguous_edits import designs, settings
from test_published_single_gather_edits import atomic_table
from test_unshared_native_lengths import author_length

from sewable.core.sleeve_record import pack_unilateral_edit, unpack_unilateral_edit

EDITIONS = ("1.15.3", "1.14.1")
STATES = ("plain", "both")


def right_panels(doc):
    panels = doc["pattern"]["panels"]
    return canonical([panels["right_sleeve_f"], panels["right_sleeve_b"]])


def select_receipt(doc, public):
    observed, measured = right_panels(doc), ratio(doc)
    ranks = []
    for v, library in enumerate(public):
        for state in STATES:
            nominal = library[state]
            ranks.append(
                (
                    int(observed != right_panels(nominal)),
                    float(abs(measured[1] - ratio(nominal)[1])),
                    v,
                    state,
                )
            )
    # With an exact right-panel match, compare only edition and endpoint in a tie.
    exact = sorted((v, state) for mismatch, _, v, state in ranks if not mismatch)
    if exact:
        version, state = exact[0]
        return version, state, len(exact)
    _, _, version, state = min(ranks)
    return version, state, 0


def worker(a):
    if (
        scipy.__version__ != EDITIONS[a.version]
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Wrong native edition")
    cfg = load_yaml(a.folder / (a.folder.name + "_design_params.yaml"))["design"]
    nominal = cfg["left"]["sleeve"]["length"]["v"]
    data = read(a.input)
    if a.action == "author":
        out = designs(a.gid, a.folder, cfg, data["length"])
    elif a.action == "public":
        out = {
            s: draft_design(a.gid, a.folder, settings(cfg, s, nominal)) for s in STATES
        }
    elif a.action == "infer":
        out = {}
        for key, item in data.items():
            doc, state = item["doc"], item["state"]
            fitted, _ = fit_length(
                doc,
                settings(cfg, state, None),
                a.folder / (a.folder.name + "_body_measurements.yaml"),
                a.gid,
            )
            interval, _ = compatible_interval(a.gid, a.folder, cfg, doc, state)
            out[key] = {"fit": fitted, "interval": interval}
    else:
        out = {}
        for value in data:
            out[str(value)] = {
                key: draft_design(a.gid, a.folder, settings(cfg, key, value))
                for key in ("left", "right", "edit_left", "edit_right")
            }
    a.output.write_text(json.dumps(out, allow_nan=False))


def run(a):
    plan = a.cohort / "protocol.json"
    item = read(plan)["roster"][a.rank - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    design_file = folder / (folder.name + "_design_params.yaml")
    if digest(design_file) != item["design"]:
        raise ValueError("Public template changed")
    slot = load_yaml(design_file)["design"]["left"]["sleeve"]["length"]
    lo, hi = slot["range"]
    nominal = slot["v"]
    private = (
        author_length(gid, a.style, lo, hi)
        if a.style != "offset"
        else nominal + (0.08 if nominal < (hi + lo) / 2 else -0.08) * (hi - lo)
    )
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "rank": a.rank,
            "style": a.style,
            "editions": list(EDITIONS),
            "native_sleeve_source": SLEEVE_SOURCE,
            "tasks": "independent incoming and source editions, two symmetric receipt endpoints, two unilateral source sides, same private left length across histories",
            "receive": "match nominal right sleeve native panels to infer receipt edition and damage state, fit private length in inferred edition, test its compatible extremes in the requested output edition",
            "wire": "upper six bits quantized length; bit 1 source edition (0=current); bit 0 true side (0=left)",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    rows = []
    with TemporaryDirectory(dir=a.out) as t:
        tmp = Path(t)

        def execute(action, version, data):
            inp, out = tmp / "in.json", tmp / "out.json"
            inp.write_text(json.dumps(data, allow_nan=False))
            env = os.environ.copy()
            if version:
                env["PYTHONPATH"] = str(a.overlay) + os.pathsep + env["PYTHONPATH"]
            subprocess.run(
                [sys.executable, __file__, action, gid, folder, str(version), inp, out],
                env=env,
                check=True,
            )
            return read(out)

        sources = [execute("author", v, {"length": private}) for v in range(2)]
        public = [execute("public", v, {}) for v in range(2)]
        routing, tasks = {}, [{}, {}]
        for w, cuts in enumerate(sources):
            for label in STATES:
                key = f"{w}-{label}"
                doc = cuts[label]
                v, state, n = select_receipt(doc, public)
                guess = SIDES[int(np.argmax(ratio(doc)))]
                routing[key] = (v, state, n, guess)
                tasks[v][key] = {"doc": doc, "state": state}
        fits = {}
        for v, batch in enumerate(tasks):
            if batch:
                fits.update(execute("infer", v, batch))
        wires = {
            (side, v): pack_unilateral_edit(side, v, private, (lo, hi))
            for side in SIDES
            for v in range(2)
        }
        decoded = {
            k: unpack_unilateral_edit(wire, (lo, hi)) for k, wire in wires.items()
        }
        values = {nominal, *(z[2] for z in decoded.values())}
        for res in fits.values():
            values.update(res["interval"])
            if res["fit"] is not None:
                values.add(res["fit"])
        actions = [execute("actions", v, sorted(values)) for v in range(2)]
        for w in range(2):
            for label in STATES:
                key = f"{w}-{label}"
                inv, state, exact, guess = routing[key]
                fit, span = fits[key]["fit"], fits[key]["interval"]
                center = span[1] if len(span) == 3 else fit
                for src in range(2):
                    for side in SIDES:
                        known, version, length = decoded[side, src]
                        gaps = []
                        if len(span) >= 2:
                            for name in (known, "edit_" + known):
                                first, last = (
                                    actions[version][str(n)][name]
                                    for n in (span[0], span[-1])
                                )
                                gaps.append(placed_separation(first, last))
                        ask = fit is None or any(g is None or g > 6 for g in gaps)
                        methods = (
                            ("geometry", guess, inv, fit, 0, 0),
                            ("side", known, inv, fit, 1, 0),
                            ("edition", guess, version, fit, 1, 0),
                            ("header_fit", known, version, fit, 2, 0),
                            ("header_center", known, version, center, 2, 0),
                            (
                                "adaptive",
                                known,
                                version,
                                length if ask else center,
                                2 + 6 * int(ask),
                                int(ask),
                            ),
                            ("packed", known, version, length, 8, 0),
                        )
                        cache = {}
                        for method, pick, v, value, bits, extra in methods:
                            choice = (pick, v, value)
                            if choice not in cache:
                                library = actions[v].get(str(value), {})
                                grades = []
                                for prefix in ("", "edit_"):
                                    passed, _, mm = score(
                                        library.get(prefix + pick),
                                        sources[src][prefix + side],
                                    )
                                    grades.append(
                                        (
                                            bool(passed and mm is not None and mm <= 3),
                                            mm,
                                        )
                                    )
                                cache[choice] = grades
                            repair, edit = cache[choice]
                            rows.append(
                                {
                                    "rank": a.rank,
                                    "style": a.style,
                                    "received_edition": w,
                                    "source_edition": src,
                                    "receipt": label,
                                    "side": side,
                                    "method": method,
                                    "inferred_edition": inv,
                                    "inferred_state": state,
                                    "exact_templates": exact,
                                    "side_guess": guess,
                                    "compatible": len(span),
                                    "target_gap_mm": max(gaps)
                                    if gaps and None not in gaps
                                    else None,
                                    "topology_gap": int(None in gaps),
                                    "reply_bits": bits,
                                    "reply_bytes": int(bits > 0) + extra,
                                    "extra_request": extra,
                                    "repair_mm": repair[1],
                                    "edit_mm": edit[1],
                                    "joint": int(repair[0] and edit[0]),
                                }
                            )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("author", "public", "infer", "actions"):
        t = sub.add_parser(action)
        t.add_argument("gid")
        t.add_argument("folder", type=Path)
        t.add_argument("version", type=int, choices=(0, 1))
        t.add_argument("input", type=Path)
        t.add_argument("output", type=Path)
    t = sub.add_parser("trial")
    for name in ("data", "cohort", "overlay", "out"):
        t.add_argument(name, type=Path)
    t.add_argument("--rank", type=int, required=True)
    t.add_argument("--style", choices=("lower", "upper", "offset"), required=True)
    args = p.parse_args()
    if args.action == "trial":
        run(args)
    else:
        worker(args)
