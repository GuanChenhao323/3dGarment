"""Measure what a hidden current sleeve length costs after a legitimate design edit."""

import argparse
from copy import deepcopy
from pathlib import Path

from apply_sleeve_record import apply, encode, infer_current, leaves
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from infer_received_sleeve_length import fit_length, ruler_length
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_sleeve_material_repair import read as table
from test_native_sleeve_placement_deltas import world_error
from test_published_single_gather_edits import atomic_table, metric
from test_sleeve_records_without_current_settings import mixed_receipt


def one(a, n, item):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    pp = folder / (folder.name + "_design_params.yaml")
    body = folder / (folder.name + "_body_measurements.yaml")
    if digest(pp) != item["design"]:
        raise ValueError("Wrong source")
    original = load_yaml(pp)["design"]
    qs = tuple(v["v"] for v in leaves(original))
    bounds = tuple(v["range"] for v in leaves(original))
    old = original["left"]["sleeve"]["length"]["v"]
    current = deepcopy(original)
    leg = current["left"]["sleeve"]["length"]
    true = old + 0.12 if old + 0.12 <= leg["range"][1] else old - 0.12
    leg["v"] = true

    def draft(d, values):
        fresh = deepcopy(d)
        for v, q in zip(leaves(fresh), values, strict=True):
            v["v"] = q
        return draft_design(gid, folder, fresh, body_file=body)

    packet = encode(draft(original, qs), original)
    receipt = draft(current, mixed_receipt(gid, bounds))
    edited = tuple(
        min(hi, q + 0.05) if q > 1 else 1.0
        for q, (_, hi) in zip(qs, bounds, strict=True)
    )
    targets = draft(current, qs), draft(current, edited)
    stripped = deepcopy(current)
    del stripped["left"]["sleeve"]["length"]["v"]
    for leaf in leaves(stripped):
        del leaf["v"]
    inferred, _ = infer_current(receipt, stripped)
    if a.ruler_only:
        info = {}
        methods = [("ruler", ruler_length(receipt, inferred, body))]
    else:
        blind, info = fit_length(receipt, inferred, body, gid)
        methods = [("current", true), ("stale", old), ("fit", blind)]
    oracle = next(
        r
        for r in table(a.placement / f"r{n:03}.csv")
        if r["method"] == "update_origins"
    )
    rows = []
    for name, v in methods:
        pair = (None, None)
        if v is not None:
            template = deepcopy(inferred)
            template["left"]["sleeve"]["length"]["v"] = v
            try:
                pair = apply(
                    receipt,
                    template,
                    body,
                    gid,
                    packet,
                    0.05,
                    update_panel_origins=True,
                )
            except ValueError as exc:
                if str(exc) != "Native sleeve edit changed incompatible topology":
                    raise
        err = [
            world_error(doc, ref) if doc is not None else None
            for doc, ref in zip(pair, targets, strict=True)
        ]
        paper = all(
            metric(doc, ref)["full"] for doc, ref in zip(pair, targets, strict=True)
        )
        joint = int(paper and all(x is not None and x <= 3 for x in err))
        if name == "current" and (
            joint != int(oracle["joint"])
            or any(
                abs(x - float(oracle[k])) > 1e-6
                for x, k in zip(err, ("repair_world_mm", "edit_world_mm"), strict=True)
            )
        ):
            raise ValueError("Current-length control diverged")
        rows.append(
            dict(
                rank=n,
                method=name,
                source=item["mask"],
                value=v,
                truth=true,
                absolute_length_error=abs(v - true) if v is not None else None,
                paper_joint=int(paper),
                joint=joint,
                repair_world_mm=err[0],
                edit_world_mm=err[1],
                **{
                    k: info.get(k) if name == "fit" else None
                    for k in (
                        "drafts",
                        "sampled_plateau_lo",
                        "sampled_plateau_hi",
                        "fit_rms_mm",
                    )
                },
            )
        )
    return rows


def run(a):
    p = a.study / "protocol.json"
    if read(a.placement / "protocol.json")["study"] != digest(p):
        raise ValueError("Different cohort")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "study": digest(p),
            "ruler_only": a.ruler_only,
            "controls": digest(a.placement / "scores.csv"),
            "fit": digest(Path(__file__).with_name("infer_received_sleeve_length.py")),
            "receiver": digest(Path(__file__).with_name("apply_sleeve_record.py")),
            "script": digest(Path(__file__)),
        },
    )
    roster = read(p)["roster"]
    rows = []
    for n, item in enumerate(roster[:1] if a.first else roster, 1):
        path = a.out / f"r{n:03}.csv"
        if not path.exists():
            atomic_table(path, one(a, n, item))
        rows.extend(table(path))
    if not a.first:
        atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "study", "placement", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--ruler-only", action="store_true")
    run(p.parse_args())
