"""Classify a receipt with one simulated reference using magnitudes calibrated on paired donors."""

import argparse
import csv
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from learn_paired_sleeve_image_direction import save_scores
from localize_sleeve_damage import digest

TAGS = ("plain0", "gather0", "keep1")


def load_bank(root, gids, start):
    result = {}
    for idx, gid in enumerate(gids, start):
        for t in TAGS:
            with np.load(root / f"feature_{idx}_{t}.npz") as values:
                result[gid, t] = {k: values[k] for k in values.files}
    return result


def controls(path):
    with path.open(newline="") as f:
        out = {}
        for r in csv.DictReader(f):
            action = r.get("action")
            if "method" in r:
                action = r["method"]
            if action in ("repair", "keep"):
                out[
                    r.get("block", "external"), int(r["rank"]), r["history"], action
                ] = r
    return out


def run(a):
    p = read(a.prior / "protocol.json")
    orig = read(a.study / "protocol.json")
    if (
        p["study"] != digest(a.study / "protocol.json")
        or digest(a.original_controls) != p["controls"]
    ):
        raise ValueError("Different original study or controls")
    donors = p["donors"]
    old = {v["gid"]: v for v in orig["cases"].values()}
    bank = load_bank(a.prior, donors + list(old), 0)
    if a.external:
        ext = read(a.external / "protocol.json")
        if ext["prior"] != digest(a.prior / "protocol.json") or ext["target"] != digest(
            a.external_images / "summary.json"
        ):
            raise ValueError("Different transfer protocol")
        tests = {
            gid: {"block": "external", "rank": i}
            for i, gid in enumerate(sorted(read(a.external_images / "summary.json")), 1)
        }
        if set(tests) & (set(old) | set(donors)):
            raise ValueError("Overlapping external designs")
        bank.update(load_bank(a.external, list(tests), 1))
        ctrl = controls(a.external / "controls.csv")
        groups = {"four": donors, "twelve": donors + list(old)}
    else:
        tests = old
        ctrl = controls(a.original_controls)
        groups = {"four": donors}
    if len(ctrl) != 4 * len(tests):
        raise ValueError("Missing executed CAD control")
    rows = []
    for cohort, training in groups.items():
        for feature in ("pixels", "vision_global", "vision_spatial"):

            def vec(gid, tag, feature=feature):
                return bank[gid, tag][feature]

            def dist(gid, tag, vec=vec):
                return float(np.linalg.norm(vec(gid, tag) - vec(gid, "keep1")))

            for gid, c in tests.items():
                nearest = sorted(
                    training,
                    key=lambda g: np.linalg.norm(vec(g, "keep1") - vec(gid, "keep1")),
                )
                for method, refs in (
                    ("pooled", training),
                    ("nearest3", nearest[:3]),
                    ("farthest3", nearest[-3:]),
                ):
                    mid = float(
                        np.mean(
                            [
                                np.median([dist(g, t) for g in refs])
                                for t in ("plain0", "gather0")
                            ]
                        )
                    )
                    for history in ("plain", "gather"):
                        d = dist(gid, history + "0")
                        act = "repair" if d > mid else "keep"
                        outcome = ctrl[c["block"], c["rank"], history, act]
                        rows.append(
                            {
                                "block": c["block"],
                                "rank": c["rank"],
                                "donors": cohort,
                                "feature": feature,
                                "method": method,
                                "history": history,
                                "distance": d,
                                "threshold": mid,
                                "action": act,
                                "correct": int(
                                    (history == "plain") == (act == "repair")
                                ),
                                "repair": outcome["repair"],
                                "edit": outcome["edit"],
                                "joint": outcome["joint"],
                            }
                        )
    save_scores(a.output, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "study", "original_controls", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--external", type=Path)
    p.add_argument("--external-images", type=Path)
    a = p.parse_args()
    if bool(a.external) != bool(a.external_images):
        p.error("Supply both transfer paths")
    run(a)
