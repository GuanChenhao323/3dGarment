"""Choose between two equal-length cap outlines from the area of a registered released sleeve panel."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import identify_unfolded_sleeve_cap as unfold
import numpy as np
from decode_sleeve_curve_branches import branch
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from read_cap_hem_geodesics import decide, measure
from register_paired_sleeve_bodies import load_yaml
from scipy.integrate import quad
from test_equal_mark_cap_branches import independent_length, other_root, simple
from test_published_sleeves_frozen_v2 import roster
from test_released_sleeve_area import area
from test_shared_sleeve_reach_families import save
from test_sleeve_curve_witness import front_caps, set_caps
from test_transverse_sleeve_tape import (
    BoxMesh,
    panel_registration,
    registered_patch,
    release_surface,
    resolution,
)

from sewable.core.pattern import load_garmentcode

FRONT = "right_sleeve_f"
BACK = "right_sleeve_b"


def cut_area(panel):
    def integral(edge):
        def density(t):
            x, y = edge.point(t)
            dx, dy = edge.deriv(t)
            return (x * dy - y * dx) / 2

        return quad(density, 0, 1, epsabs=1e-7)[0]

    return abs(sum(integral(e) for e in panel.edges))


def choose(reading, original, alternate):
    difference = abs(reading - alternate) - abs(reading - original)
    return (
        "tie"
        if abs(difference) <= 1e-6
        else ("original" if difference > 0 else "alternate")
    )


def evaluate(a, n, c, w):
    f = a.data.joinpath(*c["gid"].split("__"))
    sid = f.name
    sp = f / (sid + "_specification.json")
    if digest(sp) != c["spec"]:
        raise ValueError("Changed registered source")
    doc = read(sp)
    orig = load_garmentcode(doc)
    arm = 10 * load_yaml(f / (sid + "_body_measurements.yaml"))["body"]["arm_length"]
    roles = front_caps(orig, arm)
    row = {"rank": n, "registered": 0, "supported": 0}
    if not roles:
        return {**row, "reason": "missing_cubic"}
    changes = {
        s: other_root(fr.coordinates(orig.edge(ref)), fr.chord)
        for s, (ref, fr) in roles.items()
    }
    if any(v is None for v in changes.values()):
        return {**row, "reason": "missing_second_root"}
    alternate = set_caps(doc, orig, roles, changes)
    alt = load_garmentcode(alternate)
    if any(
        not simple(candidate.panels[ref[0]])
        for candidate in (orig, alt)
        for ref, _ in roles.values()
    ):
        return {**row, "reason": "invalid_outline"}
    ref, fr = roles["right"]
    if ref[0] != FRONT:
        raise ValueError("Unexpected front panel")
    e, g = orig.edge(ref), alt.edge(ref)
    if abs(independent_length(e) - independent_length(g)) > 1e-5:
        raise ValueError("Arclength constraint violated")
    ao, aa, back = [
        cut_area(panel)
        for panel in (orig.panels[FRONT], alt.panels[FRONT], orig.panels[BACK])
    ]
    b = branch(fr.coordinates(e), fr.chord)
    if branch(fr.coordinates(g), fr.chord) == b:
        raise ValueError("Both candidates lie on one branch")
    row.update(
        supported=1,
        original_branch=b,
        original_mm2=ao,
        alternate_mm2=aa,
        back_mm2=back,
        smaller_guess=choose(0, ao, aa),
        larger_guess=choose(2 * max(ao, aa), ao, aa),
        source_area_guess=choose(ao, ao, aa),
    )
    doc["pattern"]["panel_order"] = [
        s for s in doc["pattern"]["panel_order"] if s is not None
    ]
    record_json(w / sp.name, doc)
    mesh = BoxMesh(str(w / sp.name), resolution(f.parent))
    mesh.load()
    surface = release_surface(f, sid)
    patches = {}
    for panel, key in ((FRONT, "front"), (BACK, "back")):
        faces, hits, _, xyz, archive = panel_registration(mesh, surface, name=panel)
        patch, missing = registered_patch(faces, hits, xyz, archive)
        if patch is None:
            row[key + "_missing"] = missing
            continue
        patches[panel] = patch
        row[key + "_faces"] = len(faces)
        row[key + "_drape_mm2"] = area(patch, faces)
        native = mesh.panels[panel]
        row[key + "_mesh_rest_mm2"] = area(
            10 * np.asarray(native.panel_vertices), faces
        )
    if "front_drape_mm2" in row:
        row["surface_guess"] = choose(row["front_drape_mm2"], ao, aa)
        row["registered"] = 1
        if "back_drape_mm2" in row:
            reading = row["front_drape_mm2"] * back / row["back_drape_mm2"]
            row.update(calibrated_mm2=reading, calibrated_guess=choose(reading, ao, aa))
    if a.tapes or a.unfold:
        other = w / "alternate"
        other.mkdir()
        alternate["pattern"]["panel_order"] = doc["pattern"]["panel_order"]
        record_json(other / sp.name, alternate)
        altmesh = BoxMesh(str(other / sp.name), resolution(f.parent))
        altmesh.load()
        if a.unfold:
            row.update(
                unfold.decide(
                    unfold.template(doc, mesh),
                    unfold.template(alternate, altmesh),
                    unfold.observation(doc, mesh, patches),
                )
            )
        if a.tapes:
            row.update(
                decide(
                    measure(doc, mesh, arm),
                    measure(alternate, altmesh, arm),
                    measure(doc, mesh, arm, patches),
                )
            )
    return row


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "registration.json",
        {
            "roster": digest(a.study / "registration.json"),
            "code": digest(Path(__file__)),
            "panel": FRONT,
            "control_panel": BACK,
            "tapes": a.tapes,
            "unfold": a.unfold,
        },
    )
    rows = []
    for n, h, c, _ in roster(a):
        if h != "plain":
            continue
        dest = a.out / f"{n:02}.csv"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as td:
                tmp = Path(td)
                row = evaluate(a, n, c, tmp)
                p = tmp / "row.csv"
                save(p, [row])
                p.replace(dest)
        with dest.open() as stream:
            rows.extend(csv.DictReader(stream))
    if not (a.out / "all.csv").exists():
        save(a.out / "all.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "study", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--tapes", action="store_true")
    p.add_argument("--unfold", action="store_true")
    run(p.parse_args())
