"""Encode a calibration edit with one or two comparisons chosen from the received paper."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import yaml
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from resolve_plain_sleeve_reach import bounds_score, right_front, table
from sewable.core.pattern import load_garmentcode


def bisect_range(interval, observation, bits):
    low, high = interval
    code = 0
    for _ in range(bits):
        midpoint = (low + high) / 2
        above = observation > midpoint
        code = 2 * code + int(above)
        if above:
            low = midpoint
        else:
            high = midpoint
    return (low, high), code


def run(dataset, study, series, out):
    cases = read(study / "registration.json")["cases"]
    c = cases[9]
    gid = c["gid"]
    if c["ordinal"] != 114:
        raise ValueError("Different registered design")
    folder = dataset.joinpath(*gid.split("__"))
    sid = folder.name
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    length = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
        "design"
    ]["sleeve"]["length"]["v"]
    cases = [r for r in table(series) if r["policy"] == "no_query"]
    if len(cases) != 6:
        raise ValueError("Expected six registered plain-reference lengths")
    results = []
    for r in cases:
        k = float(r["length"]) / length

        def draft(q):
            return native_spec(gid, folder, q, length_multiplier=k)

        q = c["truth"]
        plain = right_front(load_garmentcode(draft(1.0)), arm)[0]
        goal = load_garmentcode(draft(q))
        dest = load_garmentcode(draft(1.1 * q))
        with TemporaryDirectory(dir=study) as td:
            work = Path(td)
            incoming = work / "receipt.json"
            incoming.write_text(json.dumps(draft(1.2)))
            details = edit_file(
                incoming,
                work / "plain.json",
                arm,
                1.0,
                absolute=True,
                program_bounds=True,
            )
            interval = details["right_sleeve_f"]["interval_mm"]
            action = edit_file(
                incoming, work / "base.json", arm, q, absolute=True, program_bounds=True
            )
            span = max(
                (
                    d["interval_mm"][1] - d["interval_mm"][0]
                    for d in action.values()
                    if d["clamped"]
                ),
                default=0.0,
            )
            trigger = span > 6.0
            if trigger != bool(int(r["trigger"])):
                raise ValueError("Changed query trigger")
            for policy in ("none", "floor_bit", "bisect_1", "bisect_2", "millimetre"):
                cut = work / (policy + ".json")
                edited = work / (policy + "_edit.json")
                observed = code = None
                kwargs = {}
                if trigger:
                    if policy in ("bisect_1", "bisect_2"):
                        observed, code = bisect_range(interval, plain, int(policy[-1]))
                        kwargs["plain_reach_range_mm"] = observed
                    elif policy == "floor_bit":
                        code = int(abs(plain - 50.0) <= 1e-6)
                        if code:
                            kwargs["plain_reach_mm"] = 50
                    elif policy == "millimetre":
                        kwargs["plain_reach_mm"] = round(plain)
                edit_file(
                    incoming, cut, arm, q, absolute=True, program_bounds=True, **kwargs
                )
                edit_file(cut, edited, arm, 1.1)
                er, _, _, rep = bounds_score(read(cut), goal)
                ee, _, _, edit = bounds_score(read(edited), dest)
                if policy == "none" and (
                    abs(er - float(r["repair_mm"])) > 1e-6
                    or abs(ee - float(r["edit_mm"])) > 1e-6
                ):
                    raise ValueError("Unconditioned editor changed")
                if policy in ("floor_bit", "millimetre"):
                    baseline = (
                        "source_bit" if policy == "floor_bit" else "rounded_measurement"
                    )
                    prior = next(
                        x
                        for x in table(series)
                        if x["length"] == r["length"] and x["policy"] == baseline
                    )
                    if (
                        abs(er - float(prior["repair_mm"])) > 1e-6
                        or abs(ee - float(prior["edit_mm"])) > 1e-6
                    ):
                        raise ValueError("Original reference path changed")
                results.append(
                    dict(
                        plain_mm=plain,
                        policy=policy,
                        prior_low=interval[0],
                        prior_high=interval[1],
                        outside_prior=int(
                            plain < interval[0] - 1e-6 or plain > interval[1] + 1e-6
                        ),
                        message=code,
                        lower=observed[0] if observed else None,
                        upper=observed[1] if observed else None,
                        repair_mm=er,
                        edit_mm=ee,
                        repair=rep,
                        edit=edit,
                        joint=rep * edit,
                    )
                )
    with out.open("x", newline="") as f:
        w = csv.DictWriter(f, results[0])
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "series", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
