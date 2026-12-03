"""Evaluate already allocated questions against original designs and edited CAD targets."""

import argparse
from collections import defaultdict
from pathlib import Path

from allocate_sleeve_question_bits import readrows, write
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from execute_published_sleeve_photo_decisions import execute
from localize_sleeve_damage import digest
from prepare_sleeve_question_budget import roster
from register_paired_sleeve_bodies import load_yaml

from sewable.core.pattern import load_garmentcode


def run(a):
    hidden = {
        (i["rank"], i["history"], i["condition"]): i
        for i in read(a.out / "pairing_private.json")
    }
    allocations = defaultdict(list)
    for r in readrows(a.out / "allocation.csv"):
        allocations[r["receipt"]].append(r)
    variants = {
        (r["overhead"], r["policy"]) for values in allocations.values() for r in values
    }
    if any(
        len(values) != len(variants)
        or {(r["overhead"], r["policy"]) for r in values} != variants
        for values in allocations.values()
    ):
        raise ValueError("Incomplete allocation grid")
    rows = []
    for n, h, c, _ in roster(read(a.out / "registration.json")):
        if a.pilot and n > 1:
            continue
        folder = a.dataset.joinpath(*c["gid"].split("__"))
        sid = folder.name
        source = folder / (sid + "_specification.json")
        if (
            digest(source) != c["spec"]
            or digest(folder / (sid + "_design_params.yaml")) != c["design"]
        ):
            raise ValueError("Changed source")
        arm = (
            10
            * load_yaml(folder / (sid + "_body_measurements.yaml"))["body"][
                "arm_length"
            ]
        )
        ref = load_garmentcode(read(source))
        target = (
            load_garmentcode(
                native_spec(c["gid"], folder, min(1.20, c["truth"] + 0.05))
            )
            if h == "gather"
            else ref
        )
        for cond in ("intact", "substituted"):
            item = hidden[n, h, cond]
            inc = Path(item["file"])
            if digest(inc) != item["receipt"]:
                raise ValueError("Changed incoming paper")
            is_gather = h == "gather"
            res = {
                x["method"]: x
                for x in execute(
                    inc,
                    source,
                    arm,
                    ref,
                    target,
                    a.out,
                    is_gather,
                    is_gather,
                    is_gather,
                )
            }
            for alloc in allocations[item["receipt"]]:
                method = {
                    "none": "received_ruler",
                    "class": "bit_received_ratio",
                    "amount": "archived_class",
                }[alloc["action"]]
                z = res[method]
                assert int(alloc["ruler"]) == int(res["received_ruler"]["selected"])
                rows.append(
                    {
                        k: alloc[k]
                        for k in (
                            "policy",
                            "overhead",
                            "budget",
                            "action",
                            "bits",
                            "cost",
                        )
                    }
                    | {
                        "rank": n,
                        "history": h,
                        "condition": cond,
                        "selected": z["selected"],
                        "correct": z["correct"],
                        "repair": z["repair"],
                        "edit": z["edit"],
                        "joint": z["joint"],
                    }
                )
    assert len(rows) == (4 if a.pilot else len(hidden)) * len(variants)
    result = "pilot" if a.pilot else "all"
    write(a.out / f"cad_{result}.csv", rows)
    if a.pilot:
        return
    summary = []
    for overhead, policy in dict.fromkeys((r["overhead"], r["policy"]) for r in rows):
        subset = [r for r in rows if (r["overhead"], r["policy"]) == (overhead, policy)]
        budget = int(subset[0]["budget"])
        cost = sum(int(r["cost"]) for r in subset)
        if policy != "all_amount" and cost > budget:
            raise ValueError("Budget overspend")
        summary.append(
            {
                "policy": policy,
                "overhead": overhead,
                "n": len(subset),
                "budget": budget,
                "cost": cost,
                "bits": sum(int(r["bits"]) for r in subset),
                "ask_class": sum(r["action"] == "class" for r in subset),
                "ask_amount": sum(r["action"] == "amount" for r in subset),
                "joint": sum(r["joint"] for r in subset),
                "repair": sum(r["repair"] for r in subset),
                "edit": sum(r["edit"] for r in subset),
            }
        )
    write(a.out / "results.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--pilot", action="store_true")
    run(p.parse_args())
