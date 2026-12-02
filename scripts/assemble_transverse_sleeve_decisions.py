"""Trace binary intent choices into four ordered material seams at repair and continuation."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from calibrate_full_sleeve_edges import ordered_curves
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from measure_front_edit_disagreement import file_functions
from restore_marked_sleeve_curves import cap_refs
from score_released_routed_seams import curve_distance

from sewable.core.pattern import load_garmentcode


def specification_key(spec):
    data = {k: spec[k] for k in ("properties", "pattern")}
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def cap_curves(path, spec, res):
    p = load_garmentcode(spec)
    roles = {}
    for name, (_, idx) in cap_refs(p).items():
        panel = p.panels[name]
        roles[name] = (
            name,
            len(panel.edges) - 1 - idx if panel.meta.get("reversed") else idx,
        )
    path.write_text(json.dumps(spec, allow_nan=False))
    return ordered_curves(path, res, roles)


def design(a, gid, rank, rows, res, tmp):
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    outputs, _ = file_functions(a, gid)
    path = tmp / (sid + "_specification.json")
    existing = {}
    for subdir in ("references", "candidates"):
        for f in (a.root / subdir / sid).glob("*/" + path.name):
            existing[specification_key(read(f))] = subdir + "/" + f.parent.name
    cache = {}

    def curves(spec):
        key = specification_key(spec)
        if key not in cache:
            cache[key] = cap_curves(path, spec, res)
        return cache[key], existing.get(key, "")

    for truth in (1.0, 1.2):
        decisions = [r for r in rows if float(r["truth"]) == truth]
        if len(decisions) != 2:
            raise ValueError("Missing registered repeat")
        targets = [curves(native_spec(gid, folder, truth * m))[0] for m in (1.0, 1.1)]
        for r in decisions:
            for rule, choice in (
                ("width", float(r["choice"])),
                ("keep", 1.2),
                ("plain", 1.0),
            ):
                for stage, spec, target in zip(
                    ("repair", "edit"), outputs(choice), targets, strict=True
                ):
                    src, matching = curves(spec)
                    gaps = [curve_distance(src[k], target[k]) for k in sorted(target)]
                    yield {
                        "rank": rank,
                        "truth": truth,
                        "repeat": r["repeat"],
                        "rule": rule,
                        "choice": choice,
                        "stage": stage,
                        "mean_seam_mm": np.mean(gaps),
                        "worst_seam_mm": max(gaps),
                        "exact_archived_input": matching,
                        **dict(zip(sorted(target), gaps, strict=True)),
                    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "dataset", "config", "decisions", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.references = a.root / "references"
    a.fields = a.root / "midpoint_replication/fields"
    reg = read(a.fields / "protocol.json")
    if reg["config"] != digest(a.config) or len(reg["cases"]) != 4:
        raise ValueError("Changed paired assembly roster")
    with a.decisions.open() as f:
        selected = [
            r
            for r in csv.DictReader(f)
            if r["source"] == "surface" and r["decoder"] == "binary"
        ]
    res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    rows = []
    for rank, gid in enumerate(reg["cases"], 1):
        with TemporaryDirectory(dir=a.output.parent) as tmp:
            group = [r for r in selected if int(r["rank"]) == rank]
            rows.extend(design(a, gid, rank, group, res, Path(tmp)))
    if len(rows) != 96:
        raise ValueError("Incomplete paired assemblies")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
