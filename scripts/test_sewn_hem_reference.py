"""Test whether the shorter sewn partner explains distal length changes and transfers to transverse repair."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import yaml
from calibrate_sleeve_from_hem import distal, observed_hem
from certify_sleeve_width_rounding import rounded
from edit_matched_cap_intents import read
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from sleeve_candidate_width import PANEL
from test_open_sleeve_intents import BLOCKS
from test_transverse_sleeve_tape import released_task, releases
from test_two_sleeve_widths import estimate

HOLDOUT = {
    "crossing": (1025, 1152, 5, "cap_transverse_geo_five.csv"),
    "whole_opening": (641, 768, 4, "cap_transverse_geo_replication.csv"),
    "admissible": (513, 640, 4, "cap_transverse_transfer.csv"),
}


def measure_partner(pat, raw):
    panel = pat.panels[PANEL]
    edge = (PANEL, len(panel.edges) - 1 - raw if panel.meta.get("reversed") else raw)
    partners = [
        t
        for stitch in pat.stitches
        for s, t in ((stitch.a, stitch.b), (stitch.b, stitch.a))
        if s == edge
    ]
    if len(partners) > 1:
        raise ValueError("Multiple sewing addresses for the same hem")
    return pat.edge(partners[0]).length() if partners else None


def garment(gid, folder, truth, ref, cached, tmp):
    actual, repair, grade = released_task(gid, folder, truth, tmp, program_bounds=True)
    pat = load_garmentcode(read(repair(1.2)))
    arm = (
        10
        * yaml.safe_load(
            (folder / (folder.name + "_body_measurements.yaml")).read_text()
        )["body"]["arm_length"]
    )
    received = distal(pat, arm)
    if cached is None:
        original = distal(actual, arm)
        observed, reason = observed_hem(folder, original, received, tmp)
    else:
        observed = float(cached["draped_hem_mm"]) if cached["draped_hem_mm"] else None
        reason = cached["reason"]
        if (received is None) != (cached["received_hem_mm"] == "") or (
            received and abs(received[1] - float(cached["received_hem_mm"])) > 1e-5
        ):
            raise ValueError("Previous distal control changed")
    sleeve = received[1] if received else None
    mate = measure_partner(pat, received[0]) if received else None
    if received and received[2] != (mate is not None):
        raise ValueError("Changed seam role")
    hem = rounded(observed, 5) if observed else None
    shorter = min(sleeve, mate) if mate is not None else sleeve
    for mode in ("none", "sleeve", "free_only", "shorter"):
        reference = shorter if mode == "shorter" else sleeve
        scale = (
            1.0
            if mode == "none" or (mode == "free_only" and mate is not None)
            else (reference / hem if reference and hem else None)
        )
        ratio = (
            estimate([ref["reading"] * scale], [ref["low"]], [ref["high"]])
            if scale is not None and ref["reading"] is not None
            else None
        )
        rep, edit = grade(ratio)
        if (
            mode == "none"
            and ratio != ref["choice"]
            and (
                ratio is None
                or ref["choice"] is None
                or abs(ratio - ref["choice"]) > 1e-8
            )
        ):
            raise ValueError("Archived width prediction did not reproduce")
        if (
            cached is not None
            and mode == "sleeve"
            and rep * edit != int(cached["joint"])
        ):
            raise ValueError("Previous sleeve-only CAD result changed")
        yield dict(
            method=mode,
            received_hem_mm=sleeve,
            partner_mm=mate,
            observed_mm=observed,
            sewn=int(mate is not None) if received else None,
            reason=reason,
            choice=ratio,
            repair=rep,
            edit=edit,
            joint=rep * edit,
        )


def num(x):
    return float(x) if x != "" else None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "reports", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--holdout", action="store_true")
    a = p.parse_args()
    hem = {
        (r["block"], int(r["rank"])): r
        for r in table(a.reports / "cap_hem_width_calibration.csv")
        if r["step"] == "5" and r["station"] == "quarter" and r["method"] == "distal"
    }
    used = set()
    if a.holdout:
        for block in BLOCKS:
            used.update(
                read(a.root / (block + "_prior128") / "registration.json")["cases"]
            )
    rows = []
    for block, details in (HOLDOUT if a.holdout else BLOCKS).items():
        lo, hi, n = details[:3]
        cfg = read(a.root / (block + "_prior128") / "registration.json")
        if cfg["rank_range"] != [lo, hi]:
            raise ValueError("Different source roster")
        if a.holdout:
            controls = [
                r
                for r in table(a.reports / details[3])
                if r["source"] == "geo_surface"
                and float(r["fraction"]) == 0.25
                and float(r["ruler_mm"]) == 5
            ]
        else:
            controls = [
                r
                for r in table(a.reports / ("cap_open_width_" + block + ".csv"))
                if r["method"] == "continuous"
            ]
        byrank = {int(r["rank"]): r for r in controls}
        if len(byrank) != len(controls) or len(byrank) != n:
            raise ValueError("Incomplete source measurements")
        done = set()
        for rank, gid, folder, truth, _ in releases(cfg, a.dataset):
            r = byrank[rank]
            if gid in used or rank in done or truth != float(r["ratio"]):
                raise ValueError("Overlapping designs or changed ratio")
            used.add(gid)
            done.add(rank)
            ref = {
                k: num(r[c])
                for k, c in (
                    ("reading", "reading_mm"),
                    ("choice", "choice"),
                    ("low", "low_mm"),
                    ("high", "high_mm"),
                )
            }
            with TemporaryDirectory(dir=a.output.parent) as tmp:
                rows.extend(
                    dict(block=block, rank=rank, truth=truth, **row)
                    for row in garment(
                        gid,
                        folder,
                        truth,
                        ref,
                        None if a.holdout else hem[block, rank],
                        Path(tmp),
                    )
                )
        if done != set(byrank):
            raise ValueError("Missing eligible target")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
