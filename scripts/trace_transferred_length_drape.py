"""Trace the worst transferred sleeve record from individual edges into a cold assembly."""

import argparse
import os
import subprocess
import sys
from functools import cache
from pathlib import Path

import numpy as np
import scipy
from assemble_external_arc_edit import all_caps
from assemble_external_sleeve_mounts import centers
from assemble_missed_mixed_gather import inspect_cut, prepare_settings, store
from audit_published_hem_body_contacts import native_avatar
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_personalized_length_collision import observed_doc
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import ratio, score
from test_branch_native_budget import codec, encode
from test_external_sleeve_mounts import placed_boundary
from test_joint_native_handoff import EDITIONS
from test_paired_release_grading import comparable
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table
from test_target_calibrated_native_budget import grid_layout

from sewable.core.pattern import load_garmentcode


def select(transfer):
    rows = table(transfer / "scores.csv")
    case = max(
        (r for r in rows if r["method"] == "joint6"), key=lambda r: float(r["edit_mm"])
    )
    return case, {
        r["method"]: r
        for r in rows
        if all(r[k] == case[k] for k in ("edition", "side", "stratum"))
    }


def drafts(a):
    row, arms = select(a.transfer)
    ed, side, value = int(row["edition"]), row["side"], float(row["length"])
    if scipy.__version__ != EDITIONS[ed]:
        raise ValueError("Wrong drafting edition")
    cfg = load_yaml(a.folder / (a.folder.name + "_design_params.yaml"))["design"]
    grid, split = grid_layout(table(a.grid / "scores.csv"), ed)
    lib = codec("joint6", grid, split)
    wire = encode("joint6", lib, side, ed, value, split)[0]
    if lib[wire % 32][0] != side:
        raise ValueError("Wrong decoded side")
    values = {
        "target": value,
        **{
            m: float(arms[m]["decoded_length"])
            for m in ("joint6", "uniform6", "uniform8")
        },
        "calibrated6": lib[wire % 32][1],
    }

    @cache
    def cut(v, state):
        return draft_design(a.gid, a.folder, settings(cfg, state, v))

    rows = []
    edges = []
    for stage, state in (("repair", side), ("edit", "edit_" + side)):
        target = cut(value, state)
        b = load_garmentcode(target)
        true_ratio = np.exp(ratio(target))
        for method, v in values.items():
            doc = cut(v, state)
            p = load_garmentcode(doc)
            flat, _, mm = score(doc, target)
            if not comparable(p, b) or mm is None:
                raise ValueError("Changed native topology")
            if method in arms and abs(mm - float(arms[method][stage + "_mm"])) > 1e-7:
                raise ValueError("Changed prior score")
            delta = np.exp(ratio(doc)) - true_ratio
            for name, panel in p.panels.items():
                ref = b.panels[name]
                diff = (placed_boundary(panel) - placed_boundary(ref)).reshape(
                    len(panel.edges), -1, 3
                )
                for i, (edge, desired) in enumerate(
                    zip(panel.edges, ref.edges, strict=True)
                ):
                    edges.append(
                        {
                            "stage": stage,
                            "method": method,
                            "panel": name,
                            "edge": i,
                            "kind": edge.kind,
                            "length_delta_mm": edge.length() - desired.length(),
                            "placed_mm": np.linalg.norm(diff[i], axis=1).max(),
                        }
                    )
            native = observed_doc(doc, True)
            native["pattern"]["panel_order"] = sorted(native["pattern"]["panels"])
            path = store(a.out, a.folder.name, native)
            rows.append(
                {
                    "stage": stage,
                    "method": method,
                    "cut": path.parent.name,
                    "stratum": row["stratum"],
                    "side": side,
                    "edition": ed,
                    "paper_pass": int(flat),
                    "placed_mm": mm,
                    "left_ratio_delta": delta[0],
                    "right_ratio_delta": delta[1],
                }
            )
    atomic_table(a.out / "edges.csv", edges)
    atomic_table(a.out / "routes.csv", rows)


def run(a):
    plan = a.cohort / "protocol.json"
    old = read(a.transfer / "protocol.json")
    trained = read(a.grid / "protocol.json")
    if (
        old["cohort"] != digest(plan)
        or old["training"] != digest(a.grid / "scores.csv")
        or trained["rank"] != 1
        or "donor" not in old
    ):
        raise ValueError("Different transferred garment")
    item = read(plan)["roster"][0]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Changed public design")
    sim = prepare_settings(a, folder)
    if not (a.out / "routes.csv").exists():
        case, _ = select(a.transfer)
        env = os.environ.copy()
        if int(case["edition"]):
            env["PYTHONPATH"] = str(a.overlay) + os.pathsep + env["PYTHONPATH"]
        subprocess.run(
            [sys.executable, __file__, "draft", gid, folder, a.grid, a.transfer, a.out],
            env=env,
            check=True,
        )
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "settings": digest(a.config),
            "transfer": digest(a.transfer / "scores.csv"),
            "routes": digest(a.out / "routes.csv"),
            "selection": "largest edited placement error for transferred joint6 on initial rank one; compare all paper stages and welded centers; cold edit only; contact-valid target gates candidates",
        },
    )
    rows = table(a.out / "routes.csv")

    def spec(row):
        return a.out / "cuts" / row["cut"] / (folder.name + "_specification.json")

    @cache
    def points(path, final):
        return centers(path, a.resolution, final)

    def measure(r, ref, final):
        truth = points(spec(ref), final)
        return [
            {
                "stage": r["stage"],
                "method": r["method"],
                "panel": name,
                "center_mm": float(np.linalg.norm(point - truth[name])),
            }
            for name, point in points(spec(r), final).items()
        ]

    refs = {r["stage"]: r for r in rows if r["method"] == "target"}
    if not (a.out / "welded.csv").exists():
        atomic_table(
            a.out / "welded.csv",
            [v for r in rows for v in measure(r, refs[r["stage"]], False)],
        )
    avatar = native_avatar(a.body)
    quality = []
    settled = []
    checked = {}
    for r in (r for r in rows if r["stage"] == "edit"):
        path = spec(r)
        if path not in checked:
            _, checked[path] = inspect_cut(path, a, sim, avatar, reader=all_caps)
        q = checked[path]
        quality.append({"method": r["method"], **q})
        atomic_table(a.out / "assemblies.csv", quality)
        if q["valid"]:
            settled.extend(measure(r, refs["edit"], True))
            atomic_table(a.out / "settled.csv", settled)
        elif r["method"] == "target":
            return


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="action", required=True)
    t = sp.add_parser("trial")
    for k in (
        "data",
        "cohort",
        "grid",
        "transfer",
        "overlay",
        "reference",
        "system",
        "body",
        "texture",
        "out",
    ):
        t.add_argument(k, type=lambda v: Path(v).resolve())
    w = sp.add_parser("draft")
    w.add_argument("gid")
    for k in ("folder", "grid", "transfer", "out"):
        w.add_argument(k, type=Path)
    a = p.parse_args()
    if a.action == "trial":
        run(a)
    else:
        drafts(a)
