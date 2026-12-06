"""Replay the amount-capacity test on the first left/right unilateral transfer garments."""

import argparse
from pathlib import Path

import scipy
from bound_erased_sleeve_amount import evaluate
from derive_native_length_plateau import SLEEVE_SOURCE, sleeves
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml


def run(a):
    plan = a.cohort / "protocol.json"
    if (
        digest(plan)
        != "b0663476f1117b89766bbdc3a7ab864f38699be1239c1f6f5a06b31cd3eb4680"
        or scipy.__version__ != "1.14.1"
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Unexpected fourth roster or native edition")
    roster = read(plan)["roster"]
    for index, mask in enumerate(("10", "01")):
        rank, item = next((n, r) for n, r in enumerate(roster, 1) if r["mask"] == mask)
        folder = a.data.joinpath(*item["gid"].split("__"))
        design = folder / (folder.name + "_design_params.yaml")
        if digest(design) != item["design"]:
            raise ValueError("Changed transfer garment")
        cfg = load_yaml(design)["design"]
        if (
            not cfg["left"]["enable_asym"]["v"]
            or "".join(
                str(int(b["sleeve"]["connect_ruffle"]["v"] > 1))
                for b in (cfg["left"], cfg)
            )
            != mask
        ):
            raise ValueError("Unexpected source state")
        evaluate(
            cfg,
            item,
            folder,
            index,
            a.out / mask,
            {
                "rank": rank,
                "cohort": digest(plan),
                "selection_code": digest(Path(__file__)),
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
