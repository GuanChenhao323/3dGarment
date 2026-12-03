"""Measure candidate and published target sleeves with landmarks that do not depend on cap subdivision."""

import argparse
from pathlib import Path

import numpy as np
import scipy
from archived_sleeve_ratio import joins
from calibrate_sleeve_redraft_on_source import candidate
from edit_matched_cap_intents import read
from fit_whole_sleeve_opening import opening
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def dimensions(pattern, arm):
    torso = {t[0] for s, t in joins(pattern)[1].values()}
    out = {}
    for half in ("f", "b"):
        name = "right_sleeve_" + half
        fit = opening(pattern, name, torso, arm)
        if not fit:
            continue
        p = pattern.panels[name]
        near, top = fit["near"], fit["top"]
        h = [
            i
            for i, (a, b) in enumerate(p.endpoints)
            if a not in fit["vertices"]
            and b not in fit["vertices"]
            and abs(p.vertices[a, 0] - fit["hem_x"]) < 1e-6
            and abs(p.vertices[b, 0] - fit["hem_x"]) < 1e-6
        ]
        if len(h) != 1:
            continue
        wrist = p.vertices[list(p.endpoints[h[0]])].mean(axis=0)
        unused = set(fit["edges"])
        v = near
        pieces = []
        while unused:
            (i,) = (j for j in unused if v in p.endpoints[j])
            a, b = p.endpoints[i]
            piece = p.edges[i].flatten(0.02)
            pieces.append(piece if a == v else piece[::-1])
            v = b if a == v else a
            unused.remove(i)
        if v != top:
            raise ValueError("Incomplete cap")
        xy = np.concatenate([pieces[0], *[z[1:] for z in pieces[1:]]])
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        chord = p.vertices[top] - p.vertices[near]
        vals = {
            "wrist_width": p.edges[h[0]].length(),
            "cap_length": sum(p.edges[i].length() for i in fit["edges"]),
            "cap_chord": np.linalg.norm(chord),
            "wrist_to_underarm": np.linalg.norm(wrist - p.vertices[near]),
            "wrist_to_shoulder": np.linalg.norm(wrist - p.vertices[top]),
        }
        for frac in (25, 50, 75):
            mark = np.array(
                [np.interp(dist[-1] * frac / 100, dist, xy[:, i]) for i in (0, 1)]
            )
            vals[f"wrist_to_cap_{frac}"] = np.linalg.norm(mark - wrist)
            delta = mark - p.vertices[near]
            vals[f"chord_to_cap_{frac}"] = abs(
                chord[0] * delta[1] - chord[1] * delta[0]
            ) / np.linalg.norm(chord)
        out.update({half + "_" + key: float(x) for key, x in vals.items()})
    return out


def run(a):
    reg = a.paired / "registration.json"
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "registry": digest(reg),
            "script": digest(Path(__file__)),
            "scipy": scipy.__version__,
            "include_reference": a.reference,
        },
    )
    rows = []
    for n, c in enumerate(read(reg)["cases"], 1):
        doc, path = candidate(c, a.dataset)
        f = path.parent
        arm = (
            10
            * load_yaml(f / (f.name + "_body_measurements.yaml"))["body"]["arm_length"]
        )
        sources = {"candidate": doc}
        if a.reference:
            sources["reference"] = read(path)
        for label, d in sources.items():
            measures = dimensions(load_garmentcode(d), arm)
            if not measures:
                rows.append(
                    {"rank": n, "source": label, "feature": "unavailable", "mm": None}
                )
            rows.extend(
                {"rank": n, "source": label, "feature": k, "mm": v}
                for k, v in measures.items()
            )
    save(a.out / "readings.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "paired", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--reference", action="store_true")
    run(p.parse_args())
