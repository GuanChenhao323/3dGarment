"""Compare equal-bit one-way and interactive length measurements on certified identical papers."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_sleeve_floor_information import ordered
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from localize_sleeve_damage import digest
from probe_published_plain_sleeve_reach import table
from register_paired_sleeve_bodies import load_yaml
from resolve_plain_sleeve_reach import right_front
from test_adaptive_plain_reach import bisect_range
from test_archived_sleeve_reach import evidence
from test_external_sleeve_length_handoffs import lengthen, measurements
from test_paired_release_grading import score
from test_published_sleeves_frozen_v2 import roster

from sewable.core.pattern import load_garmentcode


def packet(name, reach, interval):
    if name in ("midpoint", "source_cut"):
        return None, None, 0, 0
    if name == "fixed_short3":
        if not 50 <= reach <= 100:
            return None, None, 0, 0
        bounds, code = bisect_range((50, 100), reach, 3)
        return bounds, code, 3, 0
    if name == "interactive3":
        if not interval[0] <= reach <= interval[1]:
            return None, None, 0, 0
        bounds, code = bisect_range(interval, reach, 3)
        return bounds, code, 3, 3
    bounds, bits, _ = evidence(name, reach, *interval)
    code = {
        "always_floor": None,
        "floor_bit": int(reach < 50.5),
        "residue3": math.floor(reach / 2 + 0.5) % 8,
        "rounded_mm": math.floor(reach + 0.5),
    }[name]
    return bounds, code, bits, 0


def run(a):
    registered = read(a.frozen / "protocol.json")
    if registered["source"] != digest(a.study / "registration.json"):
        raise ValueError("Changed cohort")
    audit = table(a.collisions)
    cases = [(n, c, q) for n, h, c, q in roster(a) if h == "plain"]
    if len(audit) != 2 * len(cases) or {
        (int(x["rank"]), x["operation"]) for x in audit
    } != {(n, k) for n, _, _ in cases for k in ("repair", "length_edit")}:
        raise ValueError("Incomplete collision screen")
    rows = []
    for n, c, q in cases:
        record = next(
            r for r in audit if int(r["rank"]) == n and r["operation"] == "repair"
        )
        if record["legal"] != "1" or (not a.all_legal and record["same_native"] != "1"):
            continue
        same_paper = record["same_native"] == "1"
        d = a.dataset.joinpath(*c["gid"].split("__"))
        yaml = d / (d.name + "_design_params.yaml")
        if (
            digest(yaml) != c["design"]
            or digest(d / (d.name + "_specification.json")) != c["spec"]
        ):
            raise ValueError("Different source")
        arm = (
            10
            * load_yaml(d / (d.name + "_body_measurements.yaml"))["body"]["arm_length"]
        )
        k = load_yaml(yaml)["design"]["sleeve"]["length"]["v"]
        records = [
            r
            for r in registered["cases"].values()
            if r["rank"] == n
            and r["history"] == "plain"
            and r["condition"] == "substituted"
        ]
        (record,) = records
        if digest(Path(record["receipt"])) != record["paper_digest"]:
            raise ValueError("Changed frozen input")
        registered_spec(Path(record["receipt"]), native_spec(c["gid"], d, q))
        with TemporaryDirectory(dir=a.output.parent) as td:
            w = Path(td)
            p = w / "incoming.json"
            for label, delta in (("shorter", -0.04), ("longer", 0.04)):
                donor = ordered(
                    native_spec(c["gid"], d, q, length_multiplier=(k + delta) / k)
                )
                if label == "shorter" or not same_paper:
                    p.write_text(json.dumps(donor))
                elif read(p) != donor:
                    raise ValueError("Different incoming geometry")
                src = native_spec(c["gid"], d, None, length_multiplier=(k + delta) / k)
                target = load_garmentcode(src)
                measured = right_front(target, arm)
                reach = measured[0] if measured else None
                edit_target = load_garmentcode(
                    native_spec(
                        c["gid"], d, None, length_multiplier=(k + delta + 0.05) / k
                    )
                )
                mid = w / (label + "_mid.json")
                kw = {"absolute": True, "program_bounds": True}
                details = edit_file(p, mid, arm, 1, **kw)
                interval = details.get("right_sleeve_f", {}).get("interval_mm")
                for name in (
                    "source_cut",
                    "midpoint",
                    "always_floor",
                    "floor_bit",
                    "residue3",
                    "fixed_short3",
                    "interactive3",
                    "rounded_mm",
                ):
                    bounds, code, bits, queries = None, None, 0, 0
                    if (
                        interval
                        and interval[1] - interval[0] > 6
                        and (reach is not None or name == "always_floor")
                    ):
                        bounds, code, bits, queries = packet(name, reach, interval)
                    cut = src if name == "source_cut" else read(mid)
                    if bounds is not None:
                        path = w / (label + name + ".json")
                        edit_file(
                            p,
                            path,
                            arm,
                            1,
                            **kw,
                            plain_reach_range_mm=bounds,
                            project_evidence=True,
                        )
                        cut = read(path)
                    rp = score(cut, target)
                    m = measurements(load_garmentcode(cut), arm)
                    for anchor, fix in (("cap", False), ("wrist", True)):
                        doc = (
                            None
                            if not m
                            else lengthen(
                                cut,
                                arm,
                                m["right_sleeve_f"][0] + 0.05 * m["right_sleeve_f"][1],
                                "fraction",
                                fixed_wrist=fix,
                            )
                        )
                        ed = score(doc, edit_target)
                        rows.append(
                            {
                                "rank": n,
                                "history": label,
                                "method": name,
                                "anchor": anchor,
                                "source_reach_mm": reach,
                                "interval_lo_mm": interval[0] if interval else None,
                                "interval_hi_mm": interval[1] if interval else None,
                                "sent": code,
                                "bits": bits,
                                "queries": queries,
                                "decoded": int(bounds is not None),
                                "repair": rp["full"],
                                "repair_upper_mm": rp["sleeve_mm"],
                                "edit": ed["full"],
                                "edit_upper_mm": ed["sleeve_mm"],
                                "joint": rp["full"] * ed["full"],
                            }
                        )
    fields = (
        "rank",
        "history",
        "method",
        "anchor",
        "source_reach_mm",
        "interval_lo_mm",
        "interval_hi_mm",
        "sent",
        "bits",
        "queries",
        "decoded",
        "repair",
        "repair_upper_mm",
        "edit",
        "edit_upper_mm",
        "joint",
    )
    with TemporaryDirectory(dir=a.output.parent) as td:
        p = Path(td) / "results.csv"
        with p.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        p.replace(a.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "frozen", "collisions", "output"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--all-legal",
        action="store_true",
        help="Run all legal registered pairs, including distinguishable receipts",
    )
    run(p.parse_args())
