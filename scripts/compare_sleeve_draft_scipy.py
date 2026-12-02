"""Check native paper and continuation sensitivity to the numerical drafting environment."""

import argparse
import csv
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from audit_natural_sleeve_redrafts import compare
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from pygarment.garmentcode import operators
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from test_open_sleeve_intents import BLOCKS
from test_transverse_sleeve_tape import releases


def draft(gid, folder, multiplier):
    results = []
    minimize = operators.minimize

    def tracked(*args, **kwargs):
        result = minimize(*args, **kwargs)
        if kwargs.get("method") == "L-BFGS-B":
            results.append(bool(result.success))
        return result

    operators.minimize = tracked
    try:
        spec = native_spec(gid, folder, None, multiplier=multiplier)
    finally:
        operators.minimize = minimize
    return dict(spec=spec, fits=len(results), unsuccessful=results.count(False))


def generate(gid, folder):
    return dict(
        scipy=scipy.__version__,
        numpy=np.__version__,
        svgpathtools=importlib.metadata.version("svgpathtools"),
        plain=draft(gid, folder, 1.0),
        edit=draft(gid, folder, 1.1),
    )


def assess(gid, folder, overlay, output, ref):
    base = generate(gid, folder)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "alternate.json"
        env = dict(
            os.environ, PYTHONPATH=str(overlay) + os.pathsep + os.environ["PYTHONPATH"]
        )
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "draft",
                gid,
                str(folder),
                str(path),
            ],
            env=env,
            check=True,
        )
        old = read(path)
    if (base["scipy"], old["scipy"]) != ("1.15.3", "1.13.1") or any(
        base[k] != old[k] for k in ("numpy", "svgpathtools")
    ):
        raise ValueError("Different numerical environments than registered")
    source = load_garmentcode(read(folder / (folder.name + "_specification.json")))
    for label, trial, key, tgt in (
        ("current_release", base, "plain", source),
        ("alternate_release", old, "plain", source),
        ("alternate_current", old, "plain", load_garmentcode(base["plain"]["spec"])),
        ("alternate_current_edit", old, "edit", load_garmentcode(base["edit"]["spec"])),
    ):
        result = compare(trial[key]["spec"], tgt)
        if label == "current_release" and (
            str(result["passed"]) != ref["passed"]
            or any(
                abs(result[k] - float(ref[k])) > 1e-5
                for k in ("cap_error_mm", "contour_upper_mm")
            )
        ):
            raise ValueError("Registered native control failed to reproduce")
        yield dict(
            comparison=label,
            scipy=trial["scipy"],
            numpy=trial["numpy"],
            svgpathtools=trial["svgpathtools"],
            fits=trial[key]["fits"],
            unsuccessful=trial[key]["unsuccessful"],
            **result,
        )


def run(args):
    refs = {
        (r["block"], int(r["rank"])): r
        for r in table(args.audit)
        if r["comparison"] == "native_to_release"
    }
    rows = []
    for block, (lo, hi, n) in BLOCKS.items():
        cfg = read(args.root / (block + "_prior128") / "registration.json")
        if cfg["rank_range"] != [lo, hi]:
            raise ValueError("Changed roster")
        count = 0
        for rank, gid, folder, ratio, _ in releases(cfg, args.dataset):
            ref = refs[block, rank]
            if ratio != float(ref["ratio"]):
                raise ValueError("Changed source coefficient")
            rows.extend(
                dict(block=block, rank=rank, ratio=ratio, **r)
                for r in assess(gid, folder, args.overlay, args.output, ref)
            )
            count += 1
        if count != n:
            raise ValueError("Incomplete roster")
    if len(rows) != 120:
        raise ValueError("Incomplete drafting comparisons")
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    p = subs.add_parser("draft")
    p.add_argument("gid")
    for k in ("folder", "output"):
        p.add_argument(k, type=Path)
    p = subs.add_parser("score")
    for k in ("root", "dataset", "overlay", "audit", "output"):
        p.add_argument(k, type=Path)
    a = parser.parse_args()
    if a.mode == "draft":
        with a.output.open("x") as f:
            json.dump(generate(a.gid, a.folder), f, allow_nan=False)
    else:
        run(a)
