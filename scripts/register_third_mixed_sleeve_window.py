"""Enroll a consecutive disjoint sleeve window before evaluating source-query policies."""

import argparse
from collections import Counter
from pathlib import Path

from edit_matched_cap_intents import read
from enroll_independent_unilateral_gathers import split_candidates
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml


def run(a):
    first = a.first / "protocol.json"
    second = a.second / "protocol.json"
    plan = read(second)
    if plan["first_window"] != digest(first) or plan["positions"] != [193, 384]:
        raise ValueError("Expected the two fixed preceding windows")
    start, stop = 384, 576
    predecessors = [first, second]
    if a.after_third:
        third = a.after_third / "protocol.json"
        prior = read(third)
        if (
            prior["positions"] != [385, 576]
            or prior["first_window"] != digest(first)
            or prior["second_window"] != digest(second)
            or prior["official_split"] != digest(a.split)
        ):
            raise ValueError("Changed third-window enrollment")
        predecessors.append(third)
        start, stop = 576, 960
    if a.after_fourth:
        if not a.after_third:
            raise ValueError("The fourth-window continuation requires its predecessor")
        fourth = a.after_fourth / "protocol.json"
        prev = read(fourth)
        if (
            prev["positions"] != [577, 960]
            or prev["third_window"] != digest(third)
            or prev["second_window"] != digest(second)
            or prev["first_window"] != digest(first)
            or prev["official_split"] != digest(a.split)
        ):
            raise ValueError("Changed fourth-window enrollment")
        predecessors.append(fourth)
        start, stop = 960, 1344
    if a.after_fifth:
        if not a.after_fourth:
            raise ValueError("Missing fourth-window predecessor")
        fifth = a.after_fifth / "protocol.json"
        prior = read(fifth)
        if (
            prior["positions"] != [961, 1344]
            or prior["fourth_window"] != digest(fourth)
            or prior["third_window"] != digest(third)
            or prior["second_window"] != digest(second)
            or prior["first_window"] != digest(first)
            or prior["official_split"] != digest(a.split)
        ):
            raise ValueError("Changed fifth-window enrollment")
        predecessors.append(fifth)
        start, stop = 1344, 1728
    hashes, ordered = split_candidates(a.freeze)
    if hashes != plan["manifests"] or len(ordered) < stop:
        raise ValueError("Different test split or incomplete window")
    previous = {item["gid"] for p in predecessors for item in read(p)["roster"]}
    official = read(a.split)
    heldout = (
        set(official["test"]) - set(official["training"]) - set(official["validation"])
    )
    roster = []
    for gid in ordered[start:stop]:
        if gid in previous:
            raise ValueError("Overlapping garment")
        folder = a.data.joinpath(*gid.split("__"))
        path = folder / (folder.name + "_design_params.yaml")
        d = load_yaml(path)["design"]
        if not d["left"]["enable_asym"]["v"]:
            continue
        qs = [x["sleeve"]["connect_ruffle"]["v"] for x in (d["left"], d)]
        if min(qs) < 1 or gid.replace("__", "/") not in heldout:
            raise ValueError("Unsupported sleeve domain or shared train/test design")
        roster.append(
            {
                "gid": gid,
                "design": digest(path),
                "mask": "".join(str(int(q > 1)) for q in qs),
            }
        )
    if not roster:
        raise ValueError("Empty test window")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        dict(
            manifests=hashes,
            first_window=digest(first),
            second_window=digest(second),
            positions=[start + 1, stop],
            **({"third_window": digest(third)} if a.after_third else {}),
            **(
                {
                    "fourth_window": digest(fourth),
                    "precision_test": digest(
                        Path(__file__).with_name("test_mixed_record_precision.py")
                    ),
                }
                if a.after_fourth
                else {}
            ),
            **(
                {
                    "fifth_window": digest(fifth),
                    "sender_screen": digest(
                        Path(__file__).with_name(
                            "screen_unilateral_record_precision.py"
                        )
                    ),
                }
                if a.after_fifth
                else {}
            ),
            roster=roster,
            official_split=digest(a.split),
            versions={
                n: digest(Path(__file__).with_name(n))
                for n in (
                    Path(__file__).name,
                    "enroll_independent_unilateral_gathers.py",
                    "test_mixed_export_gather_edits.py",
                    "compare_mixed_stemnet_edits.py",
                    "query_mixed_export_disagreements.py",
                    "test_mixed_missing_gathers.py",
                )
            },
        ),
    )
    print("Enrolled", len(roster), dict(Counter(x["mask"] for x in roster)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("freeze", "data", "first", "second", "split", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--after-third", type=Path)
    p.add_argument("--after-fourth", type=Path)
    p.add_argument("--after-fifth", type=Path)
    run(p.parse_args())
