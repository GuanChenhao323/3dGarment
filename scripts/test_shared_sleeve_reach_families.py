"""Construct legal sleeve-length histories that collapse to one complete received pattern."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from audit_sleeve_floor_information import ordered
from bound_pattern_contour_distance import contour_bounds
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from fit_whole_sleeve_opening import opening
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from resolve_plain_sleeve_reach import bounds_score, right_front
from sewable.core.pattern import load_garmentcode
from test_adaptive_plain_reach import bisect_range
from transfer_sleeve_witnesses import cap_edges


def trial(folder, c, work):
    sid = folder.name
    params = folder / (sid + "_design_params.yaml")
    if (
        digest(params) != c["design"]
        or digest(folder / (sid + "_specification.json")) != c["spec"]
    ):
        raise ValueError("Registered inputs changed")
    design = yaml.safe_load(params.read_text())["design"]
    leaf = design["sleeve"]["length"]
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    q = c["truth"]

    def draft(k, factor):
        return native_spec(c["gid"], folder, factor, length_multiplier=k / leaf["v"])

    low, high = map(float, leaf["range"])
    pat = load_garmentcode(draft(high, 1.2))
    caps = list(cap_edges(canonical(pat)).values())
    sleeves = sorted({s[0] for s, t in caps})
    if len(sleeves) != 4:
        return dict(status="unsupported_interfaces"), []
    torso = {t[0] for s, t in caps}
    fits = [opening(pat, n, torso, arm) for n in sleeves]
    if any(v is None for v in fits):
        return dict(status="unsupported_opening"), []
    low = max(low, max(v["allowance"] / (0.7 * arm) for v in fits)) + 1e-7
    high = (
        min(high, min((50 + v["allowance"]) / (arm - v["span"]) for v in fits)) - 1e-7
    )
    info = dict(low=low, high=high)
    if low >= high:
        return dict(status="empty_interval", **info), []
    settings = (low, (low + high) / 2, high)
    receipts = [ordered(draft(k, 1.2)) for k in settings]
    same = all(x == receipts[0] for x in receipts[1:])
    info["same_serialized"] = int(
        all(
            canonical(load_garmentcode(x)) == canonical(load_garmentcode(receipts[0]))
            for x in receipts[1:]
        )
    )
    if not same:
        return dict(status="different_native_receipts", **info), []
    goals = [load_garmentcode(draft(k, q)) for k in settings]
    future = [load_garmentcode(draft(k, 1.1 * q)) for k in settings]
    for name, targets in (("repair", goals), ("edit", future)):
        bound = contour_bounds(targets[0], targets[-1])
        info[name + "_separation_lo_mm"] = bound["low"]
        info[name + "_separation_hi_mm"] = bound["high"]
    source = work / "received.json"
    source.write_text(json.dumps(receipts[0]))
    plain_details = edit_file(
        source, work / "plain.json", arm, 1.0, absolute=True, program_bounds=True
    )
    base = work / "default.json"
    act_details = edit_file(source, base, arm, q, absolute=True, program_bounds=True)
    span = max(
        (
            v["interval_mm"][1] - v["interval_mm"][0]
            for v in act_details.values()
            if v["clamped"]
        ),
        default=0.0,
    )
    interval = plain_details["right_sleeve_f"]["interval_mm"]
    info.update(
        status="identical",
        trigger=int(span > 6),
        prior_low=interval[0],
        prior_high=interval[1],
    )
    result = []
    predictions = {}
    for i, k in enumerate(settings):
        obs = right_front(load_garmentcode(draft(k, 1.0)), arm)[0]
        for policy in ("none", "floor_bit", "bisect_1", "bisect_2", "millimetre"):
            kwargs = {}
            code = None
            if span > 6:
                if policy == "floor_bit":
                    code = int(abs(obs - 50) <= 1e-6)
                    if code:
                        kwargs["plain_reach_mm"] = 50
                elif policy == "millimetre":
                    code = round(obs)
                    kwargs["plain_reach_mm"] = code
                elif policy.startswith("bisect_"):
                    bounds, code = bisect_range(interval, obs, int(policy[-1]))
                    kwargs["plain_reach_range_mm"] = bounds
            key = tuple(kwargs.items())
            if key not in predictions:
                idx = len(predictions)
                cut = base
                if kwargs:
                    cut = work / f"cut_{idx}.json"
                    edit_file(
                        source,
                        cut,
                        arm,
                        q,
                        absolute=True,
                        program_bounds=True,
                        **kwargs,
                    )
                edit = work / f"edit_{idx}.json"
                edit_file(cut, edit, arm, 1.1)
                predictions[key] = read(cut), read(edit)
            cut, edit = predictions[key]
            er, _, _, rep = bounds_score(cut, goals[i])
            ee, _, _, ed = bounds_score(edit, future[i])
            result.append(
                dict(
                    setting=i,
                    plain_mm=obs,
                    policy=policy,
                    message=code,
                    repair_mm=er,
                    edit_mm=ee,
                    repair=rep,
                    edit=ed,
                    joint=rep * ed,
                )
            )
    return info, result


def save(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def main(a):
    reg = a.study / "registration.json"
    stamp = dict(registration=digest(reg), source=digest(Path(__file__)))
    a.out.mkdir(exist_ok=True, parents=True)
    cases = read(reg)["cases"]
    summaries = []
    results = []
    for rank, c in enumerate(cases, 1):
        file = a.out / f"case_{rank}.json"
        if not file.exists():
            with TemporaryDirectory(dir=a.out) as tmp:
                summary, records = trial(
                    a.dataset.joinpath(*c["gid"].split("__")), c, Path(tmp)
                )
            record_json(file, dict(**stamp, summary=summary, rows=records))
        obj = read(file)
        if any(obj[k] != v for k, v in stamp.items()):
            raise ValueError("Different calibration family study")
        summaries.append(
            dict(rank=rank, ordinal=c["ordinal"], truth=c["truth"], **obj["summary"])
        )
        results.extend(dict(rank=rank, **r) for r in obj["rows"])
        if a.pilot:
            return
    save(a.out / "families.csv", summaries)
    if results:
        save(a.out / "actions.csv", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    main(p.parse_args())
