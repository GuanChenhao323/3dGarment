"""Trace three saved-paper edits and test native bounds on the two bounded requests."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from adaptive_sleeve_handoff import continue_edit, pack, restore
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from redistribute_sleeve_cap_segments import redistribute
from resolve_plain_sleeve_reach import right_front
from test_archived_fullness_requests import goal
from test_shared_sleeve_reach_families import save
from trace_balanced_sleeve_edits import grade
from transfer_archived_sleeve_cells import ratio

from sewable.core.pattern import load_garmentcode


def trial(n, c, data, w, baseline, calibrate):
    gid = c["gid"]
    folder = data.joinpath(*gid.split("__"))
    name = folder.name
    for field, ext in [
        ("spec", "_specification.json"),
        ("design", "_design_params.yaml"),
    ]:
        if digest(folder / (name + ext)) != c[field]:
            raise ValueError("Changed registered case")
    arm = (
        10
        * yaml.safe_load((folder / (name + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    paper = {}
    reference = {}
    for h, q in [("plain", 1.0), ("gather", c["truth"])]:
        paper[h] = w / (h + ".json")
        source = native_spec(gid, folder, q)
        paper[h].write_text(json.dumps(source))
        reference[h, "repair"] = load_garmentcode(source)
        for e in ("plus10", "half_excess", "double_excess"):
            reference[h, e] = load_garmentcode(native_spec(gid, folder, goal(q, e)))
    measured = None
    if calibrate:
        mark = right_front(reference["plain", "repair"], arm)
        if mark is not None:
            measured = math.floor(mark[0] + 0.5)
            if not 50 <= measured <= 1023:
                raise ValueError("Calibrated plain reach outside 10-bit domain")
    for h, source in paper.items():
        msg = pack(source)
        for view, receipt in paper.items():
            prefix = h + "_" + view
            before = w / (prefix + "_repair.json")
            action = restore(receipt, msg, arm, before)
            cuts = {"original": before}
            if action == 1.0:
                test = w / (prefix + "_bounded.json")
                desc = edit_file(
                    receipt, test, arm, 1.0, absolute=True, program_bounds=True
                )
                interval = desc.get("right_sleeve_f", {}).get("interval_mm")
                if interval and interval[1] - interval[0] > 6:
                    probe = w / (prefix + "_floor.json")
                    edit_file(
                        receipt,
                        probe,
                        arm,
                        1.0,
                        absolute=True,
                        program_bounds=True,
                        plain_reach_range_mm=(50.0, 50.5),
                        project_evidence=True,
                    )
                    cuts["floor"] = probe
            cuts.setdefault("floor", before)
            memo = {}
            policies = [
                ("original", before, False),
                ("absolute", before, True),
                ("floor", cuts["floor"], False),
                ("both", cuts["floor"], True),
            ]
            if calibrate:
                policies.extend(
                    (m, cuts["floor"], True)
                    for m in ("fixed_edit_floor", "source_floor_bit", "source_mm")
                )
            for method, cut, absolute in policies:
                raw = read(cut)
                qc = ratio(canonical(load_garmentcode(raw)))
                for e in ("repair", "plus10", "half_excess", "double_excess"):
                    bounded = absolute and e in ("half_excess", "double_excess")
                    mark = None
                    if bounded:
                        if method == "fixed_edit_floor" or (
                            method == "source_floor_bit" and measured == 50
                        ):
                            mark = 50
                        elif method == "source_mm":
                            mark = measured
                    key = (cut, e, bounded, mark)
                    if key not in memo:
                        if e == "repair":
                            result = raw
                        else:
                            dest = w / (prefix + "_next" + str(len(memo)) + ".json")
                            if e == "plus10":
                                continue_edit(cut, arm, dest)
                                result = read(dest)
                            else:
                                value = goal(qc, e)
                                if bounded and value != qc:
                                    edit_file(
                                        cut,
                                        dest,
                                        arm,
                                        value,
                                        absolute=True,
                                        program_bounds=True,
                                        plain_reach_mm=mark,
                                        project_evidence=mark is not None,
                                    )
                                else:
                                    edit_file(cut, dest, arm, value / qc)
                                result, _ = redistribute(
                                    read(dest),
                                    "protect_short",
                                    piecewise=True,
                                    prior=raw,
                                )
                        memo[key] = grade(result, reference[h, e])
                    g = memo[key]
                    if method == "original":
                        expected = baseline[
                            n, h, view, "plus10" if e == "repair" else e
                        ]
                        if g["passed"] != int(
                            expected["repair" if e == "repair" else "edit"]
                        ):
                            raise ValueError("Reference did not replay")
                    yield dict(
                        rank=n,
                        history=h,
                        receipt=view,
                        method=method,
                        stage=e,
                        floor_used=int(cut != before),
                        calibrated_bits=(
                            {"source_floor_bit": 1, "source_mm": 10}.get(method, 0)
                            if measured is not None
                            else 0
                        ),
                        calibrated_plain_mm=measured,
                        **g,
                    )


def run(a):
    reg = a.study / "registration.json"
    cases = read(reg)["cases"]
    with a.scores.open(newline="") as f:
        base = {
            (int(x["rank"]), x["history"], x["receipt"], x["request"]): x
            for x in csv.DictReader(f)
            if x["method"] == "paper"
        }
    if len(base) != 12 * len(cases):
        raise ValueError("Incomplete paper-only baseline")
    a.out.mkdir(exist_ok=True, parents=True)
    protocol = a.out / "protocol.json"
    record_json(
        protocol,
        {
            "cases": digest(reg),
            "calibrated_edit": a.calibrated_edit,
            "baseline": digest(a.scores),
            "code": digest(Path(__file__)),
            "handoff": digest(Path(__file__).with_name("adaptive_sleeve_handoff.py")),
        },
    )
    sig = digest(protocol)
    rows = []
    for n, c in enumerate(cases, 1):
        dest = a.out / f"rank{n}.json"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as td:
                r = list(trial(n, c, a.dataset, Path(td), base, a.calibrated_edit))
            record_json(dest, {"protocol": sig, "rows": r})
        saved = read(dest)
        if saved["protocol"] != sig or len(saved["rows"]) != (
            112 if a.calibrated_edit else 64
        ):
            raise ValueError("Incomplete trace")
        rows.extend(saved["rows"])
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "study", "scores", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--calibrated-edit",
        action="store_true",
        help="Allow one source query at exact equality before later edit requests",
    )
    run(p.parse_args())
