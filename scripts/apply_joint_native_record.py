"""Apply a one-byte unilateral repair/edit and retain the received waistband depth."""

import argparse
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from register_paired_sleeve_bodies import load_yaml
from test_personalized_ambiguous_edits import settings

from sewable.core.pattern import load_garmentcode
from sewable.core.sleeve_record import unpack_unilateral_edit

EDITIONS = ("1.15.3", "1.14.1")
BAND = {"wb_front", "wb_back"}


def outline_height(edges):
    ys = [e.point(t)[1] for e in edges for t in np.linspace(0, 1, 129)]
    return max(ys) - min(ys)


def style_depth(edges, style):
    if style == "StraightWB":
        return outline_height(edges)
    if style == "FittedWB":
        return sum(e.length() for e in edges if e.kind == "line") / 2
    raise ValueError("Unknown waistband style")


def waistband_fraction(receipt, cfg, body, *, use_style=False):
    style = cfg["meta"]["wb"]["v"]
    if style is None:
        return None
    if style not in ("StraightWB", "FittedWB"):
        raise ValueError("Missing waistband measurement model for this style")
    pattern = load_garmentcode(receipt, derive_flip=False)
    if use_style:
        depth = float(
            np.median(
                [style_depth(pattern.panels[n].edges, style) for n in sorted(BAND)]
            )
        )
    else:
        seams = [s for s in pattern.stitches if {s.a[0], s.b[0]} == BAND]
        if len(seams) != 2:
            raise ValueError("Expected two front-to-back waistband joins")
        widths = [
            pattern.edge(address).length() for s in seams for address in (s.a, s.b)
        ]
        if max(widths) - min(widths) > 1e-4:
            raise ValueError("The four waistband side depths disagree")
        depth = float(np.mean(widths))
    value = depth / (10 * body["hips_line"])
    lo, hi = cfg["waistband"]["width"]["range"]
    if not lo - 1e-8 <= value <= hi + 1e-8:
        raise ValueError("Recovered waistband width outside public range")
    return float(np.clip(value, lo, hi))


def waistband_component(doc):
    pattern = load_garmentcode(doc, derive_flip=False)
    if not BAND <= pattern.panels.keys():
        raise ValueError("Missing waistband panel")
    graph = {name: set() for name in pattern.panels}
    for stitch in pattern.stitches:
        a, b = stitch.a[0], stitch.b[0]
        graph[a].add(b)
        graph[b].add(a)
    seen = set(BAND)
    todo = list(BAND)
    while todo:
        for name in graph[todo.pop()] - seen:
            if name.endswith(("ftorso", "btorso")):
                continue
            seen.add(name)
            todo.append(name)
    return seen


def apply_record(gid, cfg, body, receipt, wire, mode):
    side, version, length = unpack_unilateral_edit(
        wire, cfg["left"]["sleeve"]["length"]["range"]
    )
    if scipy.__version__ != EDITIONS[version]:
        raise ValueError("Run the decoder in the recorded source edition")
    cfg = deepcopy(cfg)
    width = None
    if mode in ("measure", "style"):
        width = waistband_fraction(
            receipt, cfg, load_yaml(body)["body"], use_style=mode == "style"
        )
        if width is not None:
            cfg["waistband"]["width"]["v"] = width
    result = {
        "side": side,
        "edition": version,
        "length": length,
        "width": width,
        "mode": mode,
    }
    for name, key in (("repair", side), ("edit", "edit_" + side)):
        doc = draft_design(gid, body.parent, settings(cfg, key, length), body_file=body)
        if mode in ("copy", "component") and cfg["meta"]["wb"]["v"] is not None:
            panels = BAND
            if mode == "component":
                panels = waistband_component(receipt)
                if panels != waistband_component(doc):
                    raise ValueError("The waistband attachment graph changed")
            for panel in panels:
                doc["pattern"]["panels"][panel] = deepcopy(
                    receipt["pattern"]["panels"][panel]
                )
        result[name] = doc
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gid")
    for name in ("template", "body", "receipt", "record", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--older-overlay", type=Path, required=True)
    p.add_argument(
        "--waistband",
        choices=("nominal", "copy", "measure", "style", "component"),
        default="measure",
    )
    a = p.parse_args()
    if a.output.resolve() in {
        p.resolve() for p in (a.body, a.template, a.receipt, a.record)
    }:
        p.error("Output must be separate from the public inputs")
    cfg = load_yaml(a.template)["design"]
    wire = a.record.read_bytes()
    _, v, _ = unpack_unilateral_edit(wire, cfg["left"]["sleeve"]["length"]["range"])
    if scipy.__version__ != EDITIONS[v]:
        if os.environ.get("SEWABLE_JOINT_ROUTED") == "1":
            raise ValueError("Requested native environment unavailable")
        env = os.environ.copy()
        paths = [
            s
            for s in env.get("PYTHONPATH", "").split(os.pathsep)
            if s and Path(s).resolve() != a.older_overlay.resolve()
        ]
        if v:
            paths.insert(0, str(a.older_overlay.resolve()))
        env.update(PYTHONPATH=os.pathsep.join(paths), SEWABLE_JOINT_ROUTED="1")
        subprocess.run([sys.executable, *sys.argv], env=env, check=True)
        return
    result = apply_record(a.gid, cfg, a.body, read(a.receipt), wire, a.waistband)
    with TemporaryDirectory(dir=a.output.parent) as t:
        out = Path(t) / "result.json"
        out.write_text(json.dumps(result, allow_nan=False))
        out.replace(a.output)


if __name__ == "__main__":
    main()
