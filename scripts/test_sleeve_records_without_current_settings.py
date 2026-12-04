"""Estimate missing current sleeve settings from received paper before applying a source record."""

import argparse
import hashlib
from copy import deepcopy
from pathlib import Path

from apply_sleeve_record import apply, encode, leaves
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_sleeve_material_repair import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric
from test_unilateral_hidden_gather_amount import observed


def infer_current(pattern, template):
    ratios, active = observed(pattern, fine=True)
    design = deepcopy(template)
    values = []
    for leaf, r, flag in zip(leaves(design), ratios, active, strict=True):
        if "v" in leaf:
            raise ValueError("The estimation input must omit both current settings")
        lo, hi = leaf["range"]
        if not lo <= 1 < hi:
            raise ValueError("Unsupported current range")
        q = max(1.0, min(hi, r)) if flag else 1.0
        leaf["v"] = q
        values.append(q)
    return design, tuple(values)


def mixed_receipt(gid, bounds):
    values = []
    for side, (_, hi) in zip(("left", "right"), bounds, strict=True):
        draw = hashlib.sha256(f"current-sleeve-v1/{gid}/{side}".encode()).digest()
        u = int.from_bytes(draw[1:9], "big") / 2**64
        values.append(1.0 + (0.02 + 0.96 * u) * (hi - 1.0) if draw[0] & 1 else 1.0)
    return tuple(values)


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    cohort = read(a.study / "protocol.json")
    old = {
        (int(r["rank"]), r["arm"]): r
        for r in table(a.controls)
        if r["method"] == "fine_ruler"
    }
    record_json(
        a.out / "protocol.json",
        dict(
            study=digest(a.study / "protocol.json"),
            controls=digest(a.controls),
            script=digest(Path(__file__)),
            apply=digest(Path(__file__).with_name("apply_sleeve_record.py")),
        ),
    )
    totals = []
    for n, item in enumerate(cohort["roster"][:1] if a.first else cohort["roster"], 1):
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            here = []
            gid = item["gid"]
            folder = a.data.joinpath(*gid.split("__"))
            sid = folder.name
            cf = folder / (sid + "_design_params.yaml")
            if digest(cf) != item["design"]:
                raise ValueError("Changed native template")
            design = load_yaml(cf)["design"]
            packet = encode(read(folder / (sid + "_specification.json")), design)
            body = folder / (sid + "_body_measurements.yaml")
            template = deepcopy(design)
            params = leaves(template)
            for leaf in params:
                del leaf["v"]
            bounds = [v["range"] for v in params]
            for arm, current in (
                ("plain", (1.0, 1.0)),
                ("full", (1.4, 1.4)),
                ("mixed", mixed_receipt(gid, bounds)),
            ):
                case = prepare_actions(a.data, item, received=current)
                received = case.incoming
                supported = received is not None and case.target is not None
                known = deepcopy(template)
                for leaf, q in zip(leaves(known), current, strict=True):
                    leaf["v"] = q
                inferred, estimated = (
                    infer_current(received, template)
                    if supported
                    else (None, (None, None))
                )
                for policy, d, qs in (
                    ("given", known, current),
                    ("measured", inferred, estimated),
                ):
                    fixed = edited = None
                    if supported:
                        try:
                            fixed, edited = apply(received, d, body, gid, packet, 0.05)
                        except ValueError as e:
                            if (
                                str(e)
                                != "Native sleeve edit changed incompatible topology"
                            ):
                                raise
                    rp, ep = metric(fixed, case.source), metric(edited, case.target)
                    if arm != "mixed" and policy == "given":
                        ref = old[n, arm]
                        if (
                            any(
                                float(ref[key]) != val
                                for key, val in (
                                    ("repair", rp["full"]),
                                    ("edit", ep["full"]),
                                )
                            )
                            or abs(float(ref["repair_mm"]) - rp["sleeve_mm"]) > 1e-6
                        ):
                            raise ValueError("Registered binary action changed")
                    positive = sum(q > 1 for q in current)
                    here.append(
                        dict(
                            rank=n,
                            source=item["mask"],
                            arm=arm,
                            method=policy,
                            input_left=current[0],
                            input_right=current[1],
                            estimated_left=qs[0],
                            estimated_right=qs[1],
                            gathered_input_sides=positive,
                            receipt_available=int(supported),
                            action_available=int(
                                fixed is not None and edited is not None
                            ),
                            repair=rp["full"],
                            edit=ep["full"],
                            joint=rp["full"] * ep["full"],
                            repair_mm=rp["sleeve_mm"],
                            edit_mm=ep["sleeve_mm"],
                        )
                    )
            atomic_table(dest, here)
        totals.extend(table(dest))
    if not a.first:
        atomic_table(a.out / "scores.csv", totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "study", "controls", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--first", action="store_true")
    run(p.parse_args())
