"""Measure held-repeat silhouette retrieval under camera translation on the frozen drape pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import center_of_mass

from compare_drape_surfaces import read_surface
from drape_cap_intent_pairs import silhouette
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json


def loss(query, reference):
    return np.count_nonzero(query ^ reference) / np.count_nonzero(query | reference)


def compare(masks):
    # Reserve the maximum external displacement plus the centroid correction.
    centers = np.array([center_of_mass(m) for m in masks.values()])
    padding = 12 + int(np.ceil(np.ptp(centers, axis=0).max()))
    masks = {k: np.pad(m, padding) for k, m in masks.items()}
    centers = {k: np.asarray(center_of_mass(m)) for k, m in masks.items()}
    out = {}
    for px in (0, 1, 3, 5):
        shifts = [(0, 0)] if px == 0 else [(px, 0), (-px, 0), (0, px), (0, -px)]
        for mode in ("body_frame", "centroid"):
            margins = {}
            for key, mask in masks.items():
                kind, rep = key[:-1], int(key[-1])
                same = kind + str(1 - rep)
                other = ("plain" if kind == "gather" else "gather") + str(1 - rep)
                for dy, dx in shifts:
                    query = np.roll(mask, (dy, dx), axis=(0, 1))
                    errors = []
                    for ref in (same, other):
                        shift = np.zeros(2, dtype=int)
                        if mode == "centroid":
                            shift = np.rint(
                                centers[key] + [dy, dx] - centers[ref]
                            ).astype(int)
                        errors.append(
                            loss(query, np.roll(masks[ref], shift, axis=(0, 1)))
                        )
                    margins[f"{key}/{dy}/{dx}"] = errors[1] - errors[0]
            out[f"{mode}_{2*px}mm"] = {
                "correct": sum(x > 0 for x in margins.values()),
                "queries": len(margins),
                "margins": margins,
            }
    return out


def run(a):
    result = json.loads((a.drapes / "summary.json").read_text())
    if result["registration"] != digest(a.drapes / "registration.json"):
        raise ValueError("Different reference roster")
    cases = {}
    for gid, row in result["cases"].items():
        if "margins" not in row:
            cases[gid] = {"quality": row["quality"]}
            continue
        sid = gid.split("__")[-1]
        surfaces = {}
        for key in row["quality"]:
            rec = json.loads(
                (a.drapes / sid / key[:-1] / key[-1] / "result.json").read_text()
            )
            if rec["protocol"]["id"] != gid or rec["protocol"]["repeat"] != int(
                key[-1]
            ):
                raise ValueError("Wrong garment or realization")
            surfaces[key] = read_surface(Path(rec["drape"]["final_mesh"]), 10)
        keys = sorted(surfaces)
        scores = compare(dict(zip(keys, silhouette([surfaces[k] for k in keys]))))
        for key, previous in row["margins"]["front"].items():
            if (
                abs(scores["body_frame_0mm"]["margins"][key + "/0/0"] - previous)
                > 1e-10
            ):
                raise ValueError("Original silhouette retrieval changed")
        cases[gid] = scores
    record_json(
        a.out,
        {
            "source": digest(Path(__file__)),
            "reference": digest(a.drapes / "summary.json"),
            "cases": cases,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("drapes", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
