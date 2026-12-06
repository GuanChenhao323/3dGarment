"""Replicate the late-cutoff bound on two previously registered unilateral sleeves."""

import argparse
from copy import deepcopy
from functools import cache
from pathlib import Path

import scipy
from bound_late_gather_reductions import evaluate
from decode_native_six_bit_file import receipt_hash
from derive_native_length_plateau import SLEEVE_SOURCE, sleeves
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml


def run(a):
    plan = a.cohort / "protocol.json"
    roster = read(plan)["roster"]
    for index, mask in enumerate(("10", "01")):
        replay(a, plan, roster, index, mask)


def replay(a, plan, roster, index, mask):
    prev = a.original / mask / "protocol.json"
    reg = read(prev)
    rank, item = next((i, r) for i, r in enumerate(roster, 1) if r["mask"] == mask)
    side = ("left", "right")[index]
    if (
        digest(plan) != reg["cohort"]
        or rank != reg["rank"]
        or side != reg["side"]
        or scipy.__version__ != reg["edition"]
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Earlier registration or native edition changed")
    folder = a.data.joinpath(*item["gid"].split("__"))
    design = folder / (folder.name + "_design_params.yaml")
    if digest(design) != item["design"]:
        raise ValueError("Changed garment design")
    cfg = load_yaml(design)["design"]
    branches = (cfg["left"], cfg)
    upper = branches[index]["sleeve"]["connect_ruffle"]["range"][1]
    for branch in branches:
        branch["sleeve"]["connect_ruffle"]["v"] = 1.0

    @cache
    def cut(q):
        d = deepcopy(cfg)
        (d["left"], d)[index]["sleeve"]["connect_ruffle"]["v"] = q
        return draft_design(item["gid"], folder, d)

    erased = receipt_hash(cut(1.0))
    if erased != reg["receipt"]:
        raise ValueError("Changed erased receipt")
    evaluate(
        cut,
        upper,
        side,
        a.out / mask,
        {
            "side": side,
            "rank": rank,
            "base_protocol": digest(prev),
            "receipt": erased,
            "transfer_script": digest(Path(__file__)),
        },
    )
    cut.cache_clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "original", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
