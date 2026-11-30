"""Evaluate both rectangle editors under broad damage on the untouched 129--256 rank window."""

import argparse
import hashlib
import json
from pathlib import Path

from compare_rectangle_projections import compare
from prepare_paired_replication import write_inputs
from project_marked_rectangle import project_panels
from test_frozen_seam_memory import read_view, sha
from test_seams_after_coordinate_repair import run


def prepare(root, sparse, study):
    registered = json.loads((sparse / "protocol.json").read_text())
    ids = registered["ids"]
    if (
        registered["rank_window"] != [129, 256]
        or len(ids) != 128
        or len(set(ids)) != 128
    ):
        raise ValueError("Wrong held-out rank window")
    full, _ = read_view(root / "pert", 500)
    if set(ids).intersection(full["ids"]) or any(
        registered[k] != full[key]
        for k, key in (
            ("revision", "revision"),
            ("config", "config_sha256"),
            ("adapter", "adapter_sha256"),
        )
    ):
        raise ValueError("Frozen model or exclusion set changed")
    clean = sparse / "clean.jsonl"
    if sha(clean) != registered["subsets"]["clean"]:
        raise ValueError("Registered clean subset changed")
    clean_rows = [json.loads(line) for line in clean.read_text().splitlines()]
    wanted = set(ids)
    selected = {}
    digest = hashlib.sha256()
    with Path(full["records"]).open("rb") as f:
        for line in f:
            digest.update(line)
            row = json.loads(line)
            if row["id"] in wanted:
                if row["id"] in selected:
                    raise ValueError("Duplicate held-out input")
                selected[row["id"]] = line
    canonical = json.loads((root / "protocol.json").read_text())["val_sha256"][
        "freeze_v2_pert/sft.val.jsonl"
    ]
    if (
        digest.hexdigest() != canonical
        or full["records_sha256"] != canonical
        or set(selected) != wanted
    ):
        raise ValueError("Different broad validation input")
    for rid, c in zip(ids, clean_rows, strict=True):
        d = json.loads(selected[rid])
        if (
            rid != c["id"]
            or d["design_id"] != c["design_id"]
            or d["split"] != "val"
            or c["messages"][-1] != d["messages"][-1]
        ):
            raise ValueError("Unmatched clean and broad design")
    study.mkdir(exist_ok=False, parents=True)
    (study / "clean.jsonl").symlink_to(clean.resolve())
    write_inputs(study / "broad.jsonl", b"".join(selected[rid] for rid in ids))
    reg = dict(
        registered,
        subsets={"clean": sha(clean), "broad": sha(study / "broad.jsonl")},
        broad_source=canonical,
        primary="Paired changes in restored gathers, all restored and newly damaged joins, and whole-outline MAE. Report native failures separately.",
    )
    write_inputs(study / "protocol.json", (json.dumps(reg, indent=2) + "\n").encode())


def grade(root, study):
    run(root, study, study / "single", "fresh-broad")
    run(root, study, study / "four", "fresh-broad", editor=project_panels)
    compare(study / "single", study / "four", study / "paired_editors.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["prepare", "grade"])
    for k in ("root", "study"):
        p.add_argument(k, type=Path)
    p.add_argument("--sparse", type=Path)
    a = p.parse_args()
    if a.phase == "prepare":
        if a.sparse is None:
            p.error("Preparation requires --sparse")
        prepare(a.root, a.sparse, a.study)
    else:
        grade(a.root, a.study)
