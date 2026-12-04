"""Check the deployed receiver on authorized sleeve length edits with origin updates."""

import argparse
import json
import shutil
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from apply_sleeve_record import encode, leaves
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_sleeve_material_repair import read as table
from test_binary_sleeve_receiver import receiver
from test_native_sleeve_placement_deltas import world_error
from test_published_single_gather_edits import atomic_table, metric
from test_sleeve_records_without_current_settings import mixed_receipt


def one(a, rank, item):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    params = folder / (folder.name + "_design_params.yaml")
    if digest(params) != item["design"]:
        raise ValueError("Different enrolled garment")
    template = load_yaml(params)["design"]
    qs = tuple(v["v"] for v in leaves(template))
    bounds = tuple(v["range"] for v in leaves(template))

    def draft(settings, q):
        d = deepcopy(settings)
        for leaf, value in zip(leaves(d), q, strict=True):
            leaf["v"] = value
        return draft_design(gid, folder, d)

    packet = encode(draft(template, qs), template)
    length = template["left"]["sleeve"]["length"]
    length["v"] += 0.12 if length["v"] + 0.12 <= length["range"][1] else -0.12
    incoming = draft(template, mixed_receipt(gid, bounds))
    edited = tuple(
        min(hi, q + 0.05) if q > 1 else 1.0
        for q, (_, hi) in zip(qs, bounds, strict=True)
    )
    targets = (draft(template, qs), draft(template, edited))
    for leaf in leaves(template):
        del leaf["v"]
    if a.hidden_length:
        del template["left"]["sleeve"]["length"]["v"]
    with TemporaryDirectory(dir=Path.home() / "cache") as tmp:
        root = Path(tmp)
        (root / "input.json").write_text(json.dumps(incoming))
        (root / "current.yaml").write_text(yaml.safe_dump({"design": template}))
        (root / "record.bin").write_bytes(packet)
        shutil.copyfile(
            folder / (folder.name + "_body_measurements.yaml"), root / "body.yaml"
        )
        opened, body = receiver(
            root,
            gid,
            a.protected,
            measure_current=True,
            update_panel_origins=True,
            measure_left_length=bool(a.hidden_length),
        )
        docs = tuple(
            read(root / "outputs" / name) for name in ("repaired.json", "edited.json")
        )
    errors = [world_error(d, t) for d, t in zip(docs, targets, strict=True)]
    (ref,) = [
        r
        for r in table((a.hidden_length or a.placement) / f"r{rank:03}.csv")
        if r["method"] == ("ruler" if a.hidden_length else "update_origins")
    ]
    for x, key in zip(errors, ("repair_world_mm", "edit_world_mm"), strict=True):
        if x is None or abs(x - float(ref[key])) > 1e-6:
            raise ValueError("Placed boundaries differ from registered experiment")
    flat = all(metric(d, t)["full"] for d, t in zip(docs, targets, strict=True))
    joint = int(flat and max(errors) <= 3.0)
    if joint != int(ref["joint"]):
        raise ValueError("Different joint result")
    return {
        "rank": rank,
        "source": item["mask"],
        "wire_bytes": len(packet),
        "opened_paths": opened,
        "protected_files_opened": 0,
        "body_read": int(body),
        "joint": joint,
        "repair_world_mm": errors[0],
        "edit_world_mm": errors[1],
    }


def run(a):
    plan = a.study / "protocol.json"
    if read(a.placement / "protocol.json")["study"] != digest(plan):
        raise ValueError("Different roster")
    if a.hidden_length and read(a.hidden_length / "protocol.json")["study"] != digest(
        plan
    ):
        raise ValueError("Wrong hidden-length control cohort")
    a.protected = (a.protected_data.resolve(), a.protected_outputs.resolve())
    if not a.data.resolve().is_relative_to(
        a.protected[0]
    ) or not a.placement.resolve().is_relative_to(a.protected[1]):
        raise ValueError("Wrong protected roots")
    a.out.mkdir(parents=True, exist_ok=True)
    (Path.home() / "cache").mkdir(exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "study": digest(plan),
            "hidden_length": digest(a.hidden_length / "scores.csv")
            if a.hidden_length
            else None,
            "placement": digest(a.placement / "protocol.json"),
            "receiver": digest(Path(__file__).with_name("apply_sleeve_record.py")),
            "codec": digest(
                Path(__file__).resolve().parents[1] / "sewable/core/sleeve_record.py"
            ),
            "script": digest(Path(__file__)),
            "protected": list(map(str, a.protected)),
        },
    )
    roster = read(plan)["roster"]
    rows = []
    for rank, item in enumerate(roster[:1] if a.first else roster, 1):
        dest = a.out / f"r{rank:03}.csv"
        if not dest.exists():
            atomic_table(dest, [one(a, rank, item)])
        rows.extend(table(dest))
    if not a.first:
        atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "data",
        "study",
        "placement",
        "protected_data",
        "protected_outputs",
        "out",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument(
        "--hidden-length",
        type=Path,
        help="Use registered ruler results and omit left length from the staged template.",
    )
    run(p.parse_args())
