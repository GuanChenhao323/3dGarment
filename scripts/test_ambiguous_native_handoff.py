"""From an identical damaged receipt, repair opposite programmed histories and edit the true gather."""

import argparse
import json
import os
import subprocess
import sys
from copy import deepcopy
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from apply_native_sleeve_edit import apply_edit
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_external_sleeve_mounts import grade as placed_grade
from test_published_single_gather_edits import atomic_table, metric

from sewable.core.pattern import load_garmentcode
from sewable.core.sleeve_record import update_origins

SIDES = ("left", "right")


def render(gid, folder):
    config = load_yaml(folder / (folder.name + "_design_params.yaml"))["design"]
    bounds = [v["sleeve"]["connect_ruffle"]["range"] for v in (config["left"], config)]
    if not all(lo <= 1 < hi for lo, hi in bounds):
        raise ValueError("No public plain and gather levels")
    levels = [min(1.5, 1 + 0.75 * (hi - 1)) for _, hi in bounds]
    result = {"scipy": scipy.__version__, "numpy": np.__version__}
    for key, mask, edit in (
        ("plain", "00", False),
        ("both", "11", False),
        ("left", "10", False),
        ("right", "01", False),
        ("edit_left", "10", True),
        ("edit_right", "01", True),
    ):
        design = deepcopy(config)
        for section, flag, q, (_, hi) in zip(
            (design["left"], design), mask, levels, bounds, strict=True
        ):
            section["sleeve"]["connect_ruffle"]["v"] = (
                min(q + 0.05, hi) if edit and flag == "1" else q if flag == "1" else 1.0
            )
        result[key] = draft_design(gid, folder, design)
    return result


def lengths(doc):
    p = load_garmentcode(doc)
    values = np.zeros((2, 2))
    for st in p.stitches:
        for s, t in ((st.a, st.b), (st.b, st.a)):
            side = s[0].split("_", 1)[0]
            if (
                side in SIDES
                and s[0] in {side + "_sleeve_f", side + "_sleeve_b"}
                and t[0].endswith(("ftorso", "btorso"))
            ):
                values[SIDES.index(side)] += [p.edge(s).length(), p.edge(t).length()]
    if np.any(values <= 0):
        raise ValueError("Missing sleeve or receiving edges")
    return values


def ratio(doc):
    values = lengths(doc)
    return np.log(values[:, 0] / values[:, 1])


def transition(cut, before, after, scope, operator):
    if operator == "global":
        return update_origins(apply_edit(cut, before, after, scope), before, after)
    return apply_edit(
        cut, before, after, scope, transfer_placement=operator == "mounted"
    )


def score(doc, target):
    flat = metric(doc, target)
    world = None
    if flat["sleeve_mm"] is not None:
        world = placed_grade(doc, target, set(), "left")["placed_mm"]
    return flat["full"], flat["sleeve_mm"], world


def directions(src, donor, rank):
    rows = []
    for receipt_label in ("plain", "both"):
        receipt = src[receipt_label]
        obs = ratio(receipt)
        incoming = min(
            ("plain", "both"), key=lambda k: np.linalg.norm(obs - ratio(donor[k]))
        )
        longer = SIDES[int(obs[1] > obs[0])]

        @cache
        def replay(pred, operator):
            future = "edit_" + pred if pred in SIDES else "plain"
            cut = edited = None
            status = "ok"
            try:
                cut = transition(
                    receipt, donor[incoming], donor[pred], "both", operator
                )
                edited = transition(
                    cut,
                    donor[pred],
                    donor[future],
                    pred if pred in SIDES else "both",
                    operator,
                )
            except (KeyError, ValueError) as exc:
                status = str(exc)
            return cut, edited, status

        for hidden in SIDES:
            # The same edit request ("increase every existing gather") is issued in both histories.
            bit = bytes([int(hidden == "right")])
            decoded = SIDES[bit[0]]
            for method, pred, op in (
                ("equalize", "plain", "mounted"),
                ("longer", longer, "mounted"),
                ("side_flat", decoded, "flat"),
                ("side_global", decoded, "global"),
                ("side_mounted", decoded, "mounted"),
                ("side_donor_redraw", decoded, "redraw"),
                ("source_edition_redraw", decoded, "source"),
            ):
                future = "edit_" + pred if pred in SIDES else "plain"
                if op in ("source", "redraw"):
                    edition = src if op == "source" else donor
                    cut, edited, status = edition[pred], edition[future], "ok"
                else:
                    cut, edited, status = replay(pred, op)
                rp, rmm, rworld = score(cut, src[hidden])
                ep, emm, eworld = score(edited, src["edit_" + hidden])
                rows.append(
                    {
                        "rank": rank,
                        "source": src["scipy"],
                        "receipt": receipt_label,
                        "inferred_receipt": incoming,
                        "hidden": hidden,
                        "method": method,
                        "choice": pred,
                        "status": status,
                        "repair_flat": rp,
                        "edit_flat": ep,
                        "repair_sleeve_mm": rmm,
                        "edit_sleeve_mm": emm,
                        "repair_placed_mm": rworld,
                        "edit_placed_mm": eworld,
                        "joint": int(
                            bool(
                                rp
                                and ep
                                and rworld is not None
                                and eworld is not None
                                and max(rworld, eworld) <= 3
                            )
                        ),
                    }
                )
    return rows


def assess(a, rank, item, tmp):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Changed test program")
    current = render(gid, folder)
    dest = tmp / "old.json"
    subprocess.run(
        [sys.executable, __file__, "render", gid, folder, dest],
        env={
            **os.environ,
            "PYTHONPATH": str(a.overlay) + os.pathsep + os.environ["PYTHONPATH"],
        },
        check=True,
    )
    older = read(dest)
    if (current["scipy"], older["scipy"]) != ("1.15.3", "1.14.1") or current[
        "numpy"
    ] != older["numpy"]:
        raise ValueError("Changed editions")
    return directions(current, older, rank) + directions(older, current, rank)


def run(a):
    plan = a.cohort / "protocol.json"
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "code": digest(Path(__file__)),
            "limit": a.limit,
            "dependencies": {
                n: digest(Path(__file__).with_name(n))
                for n in (
                    "apply_native_sleeve_edit.py",
                    "transfer_sleeve_mounts.py",
                    "test_external_sleeve_mounts.py",
                    "test_subdivision_sleeve_edits.py",
                )
            },
            "histories": "counterfactual native unilateral declarations at shared per-side levels min(1.50, 1 + 0.75*(upper - 1)); source edition held fixed within twin, both receipts byte-identical across hidden sides; active level known to every method",
            "decision": "receipt class from nearest pair of donor log-length ratios; longer sleeve from receipt ratios; conditional author hint is one binary side choice; reference-edition redraw supplied additional source provenance",
            "endpoint": "repair and then increase existing gather by .05; both original flat criteria and both posed boundary maxima <=3 mm; abstentions count as failures",
        },
    )
    rows = []
    for n, item in enumerate(read(plan)["roster"][: a.limit], 1):
        out = a.out / f"r{n:03d}.csv"
        if not out.exists():
            with TemporaryDirectory(dir=a.out) as tmp:
                atomic_table(out, assess(a, n, item, Path(tmp)))
        rows.extend(table(out))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    e = subs.add_parser("render")
    e.add_argument("gid")
    e.add_argument("folder", type=Path)
    e.add_argument("dest", type=Path)
    t = subs.add_parser("trial")
    for k in ("data", "cohort", "overlay", "out"):
        t.add_argument(k, type=Path)
    t.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.action == "render":
        a.dest.write_text(json.dumps(render(a.gid, a.folder)))
    else:
        run(a)
