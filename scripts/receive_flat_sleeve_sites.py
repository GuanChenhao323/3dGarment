"""Plan a measurement on a flat GarmentCode sleeve and repair a 1.20 incoming draft from its reading."""

import argparse
import json
import math
import os
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from certify_sleeve_width_rounding import noise_infimum, rounded
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from localize_sleeve_damage import digest
from probe_program_cap_ambiguity import canonical
from sewable.core.pattern import load_garmentcode
from sleeve_candidate_width import candidate_geodesics
from transfer_sleeve_witnesses import cap_edges

RATIOS = (1.05, 1.075, 1.10, 1.125, 1.15)
SITES = tuple(i / 8 for i in range(1, 8))
FORMAT = "flat-front-sleeve-five-ratios-v1"


def response(specs):
    values = {}
    for task, spec in enumerate(specs):
        cut = load_garmentcode(spec)
        caps = cap_edges(canonical(cut))
        if len(caps) != 4:
            raise ValueError("Expected four corresponding sleeve-cap edges")
        values.update({(task, k): cut.edge(k).length() for k, _ in caps.values()})
    return values


def score_sites(sites, refs, pairs):
    margins = [
        max(noise_infimum(refs[r][s], refs[t][s], 5) for s in sites) for r, t in pairs
    ]
    return min(margins), sum(v > 0 for v in margins), sum(margins) / len(margins)


def query_sites(refs, targets, usable):
    pairs = []
    for r, t in combinations(RATIOS, 2):
        if targets[r].keys() != targets[t].keys():
            raise ValueError("Changed cap addresses across candidate histories")
        if max(abs(v - targets[t][k]) for k, v in targets[r].items()) > 6:
            pairs.append((r, t))
    if not pairs:
        raise ValueError("No incompatible cap lengths for the specified menu")
    policies = {}
    for fixed in ((0.25,), (0.25, 0.5)):
        chosen = max(
            combinations(usable, len(fixed)),
            default=(),
            key=lambda z: score_sites(z, refs, pairs),
        )
        policies["fixed" + str(len(fixed))] = fixed
        policies["chosen" + str(len(fixed))] = chosen
    return pairs, policies


def make_plan(incoming, path, arm_mm, config, count):
    if path.exists():
        raise FileExistsError(path)
    if count not in (1, 2):
        raise ValueError("Choose one or two sites")
    res = yaml.safe_load(config.read_text())["sim"]["config"]["resolution_scale"]
    refs = {}
    targets = {}
    with TemporaryDirectory(dir=path.parent) as td:
        work = Path(td)
        receipt = work / "incoming.json"
        receipt.write_bytes(incoming.read_bytes())
        for i, r in enumerate(RATIOS):
            cut = work / f"cut_{i}.json"
            edited = work / f"edit_{i}.json"
            edit_file(receipt, cut, arm_mm, r, absolute=True)
            edit_file(cut, edited, arm_mm, 1.1)
            targets[r] = response((read(cut), read(edited)))
            refs[r] = candidate_geodesics(cut, work / f"mesh_{i}", "sleeve", res, SITES)
        usable = [s for s in SITES if all(refs[r][s] is not None for r in RATIOS)]
        pairs, policies = query_sites(refs, targets, usable)
        sites = policies["chosen" + str(count)]
        if not sites:
            raise ValueError("Insufficient measurable stations on the incoming pattern")
        plan = dict(
            format=FORMAT,
            receipt_sha256=digest(receipt),
            arm_mm=arm_mm,
            stations=list(sites),
            rounding_mm=5,
            menu=list(RATIOS),
            model_margin_mm=score_sites(sites, refs, pairs)[0],
            candidate_bins=[[rounded(refs[r][s], 5) for s in sites] for r in RATIOS],
        )
        temp = work / "plan.json"
        temp.write_text(json.dumps(plan, allow_nan=False, indent=2))
        os.link(temp, path)
    return plan


def resolve_readings(plan, readings):
    if (
        plan["format"] != FORMAT
        or plan["menu"] != list(RATIOS)
        or plan["rounding_mm"] != 5
    ):
        raise ValueError("Unsupported sleeve measurement plan")
    sites = plan["stations"]
    if (
        not 1 <= len(sites) <= 2
        or sites != sorted(set(sites))
        or any(s not in SITES for s in sites)
    ):
        raise ValueError("Invalid measurement stations")
    if len(readings) != len(sites) or not all(
        math.isfinite(v) and v > 0 for v in readings
    ):
        raise ValueError(
            "Supply one positive finite width per listed station, in order"
        )
    bins = plan["candidate_bins"]
    if len(bins) != len(RATIOS) or any(len(row) != len(sites) for row in bins):
        raise ValueError("Incomplete width table")
    measured = [rounded(v, 5) for v in readings]
    return measured, [
        r for r, expected in zip(RATIOS, bins, strict=True) if measured == expected
    ]


def apply_plan(incoming, plan_path, readings, output):
    if output.exists():
        raise FileExistsError(output)
    plan = read(plan_path)
    measured, allowed = resolve_readings(plan, readings)
    with TemporaryDirectory(dir=output.parent) as td:
        work = Path(td)
        src = work / "incoming.json"
        src.write_bytes(incoming.read_bytes())
        if digest(src) != plan["receipt_sha256"]:
            raise ValueError("The supplied pattern differs from the planned receipt")
        if len(allowed) == 1:
            dest = work / "repaired.json"
            edit_file(src, dest, plan["arm_mm"], allowed[0], absolute=True)
            os.link(dest, output)
    return dict(
        readings_mm=measured,
        compatible=allowed,
        choice=allowed[0] if len(allowed) == 1 else None,
        output=str(output) if len(allowed) == 1 else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    form = modes.add_parser(
        "plan",
        help="Choose fractions along the two edges adjacent to the right front sleeve cap",
    )
    form.add_argument("incoming", type=Path)
    form.add_argument("plan", type=Path)
    form.add_argument("--arm-mm", type=float, required=True)
    form.add_argument("--sim-config", type=Path, required=True)
    form.add_argument("--count", type=int, choices=(1, 2), default=2)
    apply = modes.add_parser(
        "apply",
        help="Use flat within-panel widths measured in the order returned by plan",
    )
    apply.add_argument("incoming", type=Path)
    apply.add_argument("plan", type=Path)
    apply.add_argument("output", type=Path)
    apply.add_argument("--readings-mm", nargs="+", type=float, required=True)
    a = p.parse_args()
    info = (
        make_plan(a.incoming, a.plan, a.arm_mm, a.sim_config, a.count)
        if a.mode == "plan"
        else apply_plan(a.incoming, a.plan, a.readings_mm, a.output)
    )
    print(json.dumps(info, allow_nan=False))
