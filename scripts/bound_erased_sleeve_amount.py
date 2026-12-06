"""Test how many distinct source amounts are required after erasing a known right gather."""

import argparse
from copy import deepcopy
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy
from decode_native_six_bit_file import receipt_hash
from derive_native_length_plateau import SLEEVE_SOURCE, sleeves
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from screen_unselected_sleeve_collisions import ROSTER
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import score
from test_external_sleeve_mounts import placed_boundary, same_panel
from test_published_single_gather_edits import atomic_table

from sewable.core.pattern import load_garmentcode
from sewable.core.sleeve_prefix import pack_prefix, unpack_prefix
from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves


def run(a):
    plan = a.cohort / "protocol.json"
    if (
        digest(plan) != ROSTER
        or scipy.__version__ != "1.14.1"
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Unexpected enrolled cohort or native program")
    item = read(plan)["roster"][1]
    folder = a.data.joinpath(*item["gid"].split("__"))
    path = folder / (folder.name + "_design_params.yaml")
    if digest(path) != item["design"]:
        raise ValueError("Changed diagnostic garment")
    cfg = load_yaml(path)["design"]
    (ref,) = [
        r
        for r in table(a.variable / "rank_2.csv")
        if r["method"] == "packet"
        and r["damage"] == "delete_right"
        and r["half"] == "0"
        and r["mask"] == "01"
    ]
    if ref["joint"] != "0" or ref["estimated"] != ref["length"]:
        raise ValueError("Different original failure")
    cfg["left"]["sleeve"]["length"]["v"] = float(ref["length"])
    cfg["left"]["sleeve"]["connect_ruffle"]["v"] = 1.0
    cfg["sleeve"]["connect_ruffle"]["v"] = 1.0
    bounds = [b["sleeve"]["connect_ruffle"]["range"] for b in (cfg["left"], cfg)]
    hi = bounds[1][1]

    @cache
    def cut(q):
        d = deepcopy(cfg)
        d["sleeve"]["connect_ruffle"]["v"] = q
        return draft_design(item["gid"], folder, d)

    names = ("right_sleeve_f", "right_sleeve_b")
    topology = {}

    def boundary(q):
        pat = load_garmentcode(cut(q))
        for name in names:
            if not same_panel(
                topology.setdefault(name, pat.panels[name]), pat.panels[name]
            ):
                raise ValueError("Incompatible panel parameterizations")
        return np.concatenate([placed_boundary(pat.panels[name]) for name in names])

    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "script": digest(Path(__file__)),
            "cohort": ROSTER,
            "baseline": digest(a.variable / "rank_2.csv"),
            "edition": scipy.__version__,
            "receipt": receipt_hash(cut(1.0)),
            "rank": 2,
            "half": 0,
            "side": "right",
            "rule": "65 equal-width bin centers on full active interval. Hold length fixed. Erase the right gather, compare corresponding right-sleeve boundaries at repair and after +0.05. Report every pair.",
        },
    )
    targets, grades = [], []
    for i in range(65):
        fraction = (i + 0.5) / 65
        truth = 1.0 + fraction * (hi - 1.0)
        src = deepcopy(cfg)
        src["sleeve"]["connect_ruffle"]["v"] = truth
        erased = deepcopy(src)
        erased["sleeve"]["connect_ruffle"]["v"] = 1.0
        if erased != cfg:
            raise ValueError("Erasure changed another field")
        if i in (0, 64) and receipt_hash(
            draft_design(item["gid"], folder, erased)
        ) != receipt_hash(cut(1.0)):
            raise ValueError("Independent erased draft differs")
        targets.append((boundary(truth), boundary(min(hi, truth + 0.05))))
        for name, pack, unpack in (
            ("six", pack_sleeves, unpack_sleeves),
            ("prefix", pack_prefix, unpack_prefix),
        ):
            wire = pack("01", (1.0, truth), bounds)
            if len(wire) != 1:
                raise ValueError("Expected one byte")
            _, q = unpack(wire, bounds)
            g = [
                score(cut(min(hi, q + inc)), cut(min(hi, truth + inc)))
                for inc in (0.0, 0.05)
            ]
            grades.append(
                {
                    "i": i,
                    "fraction": fraction,
                    "q": truth,
                    "method": name,
                    "wire": wire[0],
                    "decoded": q,
                    "joint": int(
                        all(ok and mm is not None and mm <= 3 for ok, _, mm in g)
                    ),
                    "repair_mm": g[0][2],
                    "edit_mm": g[1][2],
                }
            )
    pairs = []
    for i, j in combinations(range(len(targets)), 2):
        gaps = [
            float(np.linalg.norm(x - y, axis=1).max())
            for x, y in zip(targets[i], targets[j], strict=True)
        ]
        pairs.append(
            {
                "a": i,
                "b": j,
                "repair_gap_mm": gaps[0],
                "edit_gap_mm": gaps[1],
                "incompatible": int(max(gaps) > 6.0),
            }
        )
    atomic_table(a.out / "commands.csv", grades)
    atomic_table(a.out / "pairs.csv", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "variable", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
