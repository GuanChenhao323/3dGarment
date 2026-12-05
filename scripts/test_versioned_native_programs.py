"""Test version and fullness precision when both source and edit have executable provenance."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_paired_release_grading import comparable
from test_published_single_gather_edits import atomic_table, metric

from sewable.core.pattern import load_garmentcode
from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves


def render(gid, folder, *, single_side=False):
    from copy import deepcopy

    cfg = load_yaml(folder / (folder.name + "_design_params.yaml"))["design"]
    slots = [x["sleeve"]["connect_ruffle"] for x in (cfg["left"], cfg)]
    bounds = tuple(x["range"] for x in slots)
    truth = tuple(x["v"] for x in slots)
    wire = pack_sleeves("11", truth, bounds, bilateral_bits=7)
    q = unpack_sleeves(wire, bounds)
    out = {"header": wire.hex(), "scipy": scipy.__version__, "numpy": np.__version__}
    for level, amount in (("exact", truth), ("quantized", q)):
        updated = tuple(
            min(v + 0.05, b[1]) for v, b in zip(amount, bounds, strict=True)
        )
        steps = {"repair": amount}
        if single_side:
            steps.update(left=(updated[0], amount[1]), right=(amount[0], updated[1]))
        else:
            steps["edit"] = updated
        for stage, setting in steps.items():
            design = deepcopy(cfg)
            for section, v in zip((design["left"], design), setting, strict=True):
                section["sleeve"]["connect_ruffle"]["v"] = v
            out[level + "_" + stage] = draft_design(gid, folder, design)
    return out


def assess(a, item, rank, root):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Changed source parameters")
    first = render(gid, folder)
    donor = root / "program.json"
    subprocess.run(
        [sys.executable, __file__, "render", gid, str(folder), str(donor)],
        check=True,
        env=dict(
            os.environ,
            PYTHONPATH=str(a.overlay) + os.pathsep + os.environ["PYTHONPATH"],
        ),
    )
    second = read(donor)
    if (
        (first["scipy"], second["scipy"]) != ("1.15.3", "1.14.1")
        or first["header"] != second["header"]
        or first["numpy"] != second["numpy"]
    ):
        raise ValueError("Changed program environments or amplitude packet")
    editions = [first, second]
    head = bytes.fromhex(first["header"])
    rows = []
    for i, src in enumerate(editions):
        for j, inc in enumerate(editions):
            rp_src = src["exact_repair"]
            ep_src = src["exact_edit"]
            # Copy retains the incoming source. To isolate the effect of wrong provenance
            # this control is granted its own incoming program and exact native continuation.
            for method in (
                "keep_incoming",
                "fixed_current",
                "source_version",
                "source_version_exact",
            ):
                idx = (
                    j
                    if method == "keep_incoming"
                    else (0 if method == "fixed_current" else i)
                )
                if method == "source_version":
                    packet = bytes((head[0] | (i << 7), head[1]))
                    idx = packet[0] >> 7
                    if bytes((packet[0] & 63, packet[1])) != head:
                        raise ValueError("Changed encoded amplitude")
                level = (
                    "exact"
                    if method in ("keep_incoming", "source_version_exact")
                    else "quantized"
                )
                cut, edited = (
                    editions[idx][level + "_" + stage] for stage in ("repair", "edit")
                )
                rp, ep = metric(cut, rp_src), metric(edited, ep_src)
                rows.append(
                    {
                        "rank": rank,
                        "source": src["scipy"],
                        "receipt": inc["scipy"],
                        "method": method,
                        "repair_topology": int(
                            comparable(load_garmentcode(cut), load_garmentcode(rp_src))
                        ),
                        "edit_topology": int(
                            comparable(
                                load_garmentcode(edited), load_garmentcode(ep_src)
                            )
                        ),
                        "repair": rp["full"],
                        "edit": ep["full"],
                        "joint": int(rp["full"] and ep["full"]),
                        "repair_mm": rp["sleeve_mm"],
                        "edit_mm": ep["sleeve_mm"],
                        "other_edit_mm": ep["other_mm"],
                        "cap_edit_mm": ep["cap_mm"],
                    }
                )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "roster": digest(plan),
            "code": digest(Path(__file__)),
            "source_versions": ["1.15.3", "1.14.1"],
            "targets": "direct executable native cut and +0.05 edit in each source environment; distinct from the unknown published continuation",
            "budget": "fixed or source-version two-byte payload: two 7-bit amplitudes, one version bit; exact-parameter control uses source precision; incoming control granted its own exact program",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        dest = a.out / f"r{rank:03}.csv"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as temp:
                atomic_table(dest, assess(a, item, rank, Path(temp)))
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    d = sub.add_parser("render")
    d.add_argument("gid")
    for k in ("folder", "out"):
        d.add_argument(k, type=Path)
    d.set_defaults(
        fn=lambda a: a.out.write_text(
            json.dumps(render(a.gid, a.folder), allow_nan=False)
        )
    )
    t = sub.add_parser("trial")
    for k in ("data", "cohort", "overlay", "out"):
        t.add_argument(k, type=Path)
    t.set_defaults(fn=run)
    args = p.parse_args()
    args.fn(args)
