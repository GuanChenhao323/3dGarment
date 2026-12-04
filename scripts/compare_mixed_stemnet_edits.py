"""Register the 18 observed surfaces and grade the released parameter head on both receipts."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_sleeve_material_repair import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table


def register(a):
    p = a.cohort / "protocol.json"
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        dict(enrollment=digest(p), script=digest(Path(__file__))),
    )
    for n, item in enumerate(read(p)["roster"], 1):
        gid = item["gid"]
        folder = a.data.joinpath(*gid.split("__"))
        seed = int.from_bytes(
            hashlib.sha256((gid + "/published").encode()).digest()[:4], "big"
        )
        record_json(
            a.out / f"r{n:03}.json",
            dict(surface=digest(folder / (folder.name + "_sim.ply")), seed=seed),
        )


def grade(a):
    p = a.cohort / "protocol.json"
    meta = read(a.predictions / "protocol.json")
    if meta["enrollment"] != digest(p):
        raise ValueError("Released head used a different roster")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        dict(
            enrollment=digest(p),
            predictions=digest(a.predictions / "measurements.csv"),
            steps=meta["steps"],
            threshold=1.10,
            receipts=[[1, 1], [1.5, 1.5]],
            script=digest(Path(__file__)),
        ),
    )
    rows = []
    for n, item in enumerate(read(p)["roster"], 1):
        cache = a.out / f"r{n:03}.csv"
        if not cache.exists():
            z = read(a.predictions / f"r{n:03}.json")["stemnet"]
            factors = z["factors"]
            estimates = []
            for arm, received in (("plain", (1.0, 1.0)), ("both_1.50", (1.5, 1.5))):
                actions = prepare_actions(a.data, item, received)
                for name, mask in (
                    ("threshold", tuple(q > 1.1 for q in factors)),
                    ("given_side_states", tuple(x == "1" for x in item["mask"])),
                ):
                    usable = (
                        all(z["sleeves"])
                        and all(np.isfinite(q) for q in factors)
                        and (name != "threshold" or all(q != 1.1 for q in factors))
                    )
                    qs = (
                        tuple(
                            float(np.clip(q, *bounds)) if chosen else 1.0
                            for q, chosen, bounds in zip(factors, mask, actions.bounds)
                        )
                        if usable
                        else None
                    )
                    selected = (
                        "" if qs is None else "".join(str(int(q > 1)) for q in qs)
                    )
                    rp, ep = actions.grade(qs)
                    estimates.append(
                        dict(
                            rank=n,
                            arm=arm,
                            method=name,
                            source_mask=item["mask"],
                            selected=selected,
                            returned=int(usable),
                            exact=int(selected == item["mask"]),
                            false_gathers=sum(
                                x == "1" and y == "0"
                                for x, y in zip(selected, item["mask"])
                            ),
                            missed_gathers=sum(
                                x == "0" and y == "1"
                                for x, y in zip(selected, item["mask"])
                            ),
                            joint=rp["full"] * ep["full"],
                            repair=rp["full"],
                            edit=ep["full"],
                            repair_mm=rp["sleeve_mm"],
                            edit_mm=ep["sleeve_mm"],
                        )
                    )
            atomic_table(cache, estimates)
        rows.extend(table(cache))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, func, args in (
        ("register", register, ("data", "cohort", "out")),
        ("grade", grade, ("data", "cohort", "predictions", "out")),
    ):
        p = commands.add_parser(name)
        p.set_defaults(func=func)
        for arg in args:
            p.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.func(args)
