"""Project continuous and discrete programs from the identical autonomous Free drawing."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read
from seam_fragments import signature
from transfer_typed_links import transfer

from experiments.structure import predict_physical_ratios as pred

store = pred.store
STUDY = "physical_ratio_projection"
DRAW = "draw_height_programs"
DRAW_HASH = "b78431e620a1f460d239ab21b70d7a18a8ac986b700f94e964c993071b839fd9"
METHODS = ("classic", "physical", "snapped", "shared")
SPEC = Path("docs/physical-ratio-projection.md")


def check_rules(rules, n):
    if set(rules) != set(METHODS) or any(len(v) != n for v in rules.values()):
        raise ValueError("Wrong program or address count")
    for v in rules.values():
        for before, after in zip(rules["shared"], v, strict=True):
            if before == after:
                continue
            if not (
                before
                and before[0] == "gather"
                and after
                and len(after) == 3
                and before[:2] == after[:2]
                and 1.1 <= after[2] <= 3
            ):
                raise ValueError("Unmatched program")


def project(i, items, sig):
    row, atoms, raw = items
    if (
        row["input"][pred.shared.STUDY] != sig[pred.shared.STUDY]
        or raw["input"]["height_draw"] != row["input"]["height_draw"]
        or atoms["input"]["height_draw"] != raw["input"]["height_draw"]
    ):
        raise ValueError("Different plans")
    owner = raw["owners"]["height"]
    if owner is None:
        return {"rejection": "plan"}
    entry = raw["entries"][owner]
    d = entry["drawing"]
    if d["status"] != "ok":
        return {"rejection": d["status"]}
    options = row["results"]["height"]["commands"]
    rules = {k: options[k] for k in METHODS if k != "shared"}
    rules["shared"] = atoms["predictions"]["height"]["shared"]
    check_rules(rules, len(d["geometry"]["stitches"]))
    return transfer(d, entry, rules)


@torch.no_grad()
def run(root, archive, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = read(root / pred.STUDY / "protocol.json")
    old = read(root / DRAW / "protocol.json")
    if (
        cfg["code"] != digest(Path(pred.__file__))
        or cfg["archives"] != pred.ARCHIVES
        or cfg["paired"] != old["paired"]
        or cfg["archives"]["height_draw"] != old["archives"]["height_draw"]
    ):
        raise ValueError("Wrong binding")
    helpers = signature(
        ("transfer_typed_links", "predict_receiver", "solve_local_seam_graph")
    )
    tag = {
        "archives": {
            pred.STUDY: archive,
            pred.shared.STUDY: pred.ARCHIVES[pred.shared.STUDY],
            DRAW: DRAW_HASH,
        },
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "helpers": helpers,
    }
    store.stage(root, STUDY, tag, full, published, project)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
