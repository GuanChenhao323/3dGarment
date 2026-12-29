"""Apply the frozen projection on the preselected cohort without supplying target geometry."""

import argparse
import csv
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature
from transfer_typed_links import transfer

from experiments.structure import screen_panel_swap as screen

STUDY = "panel_swap_projection"
store = screen.store
draw = screen.draw


def expanded(path):
    with path.open(encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    if [(r["arm"], r["control"]) for r in rows] != list(screen.CONTRASTS) or any(
        r["expand"] not in ("0", "1") for r in rows
    ):
        raise ValueError("Gate drift")
    return int(any(int(r["expand"]) for r in rows))


def solve(record, codes):
    item = {
        "drawing": record["drawing"],
        "peak_from_free_um": record["peak_from_coupled_um"],
    }
    item.update(
        transfer(item["drawing"], {"rules": {}, "solutions": {}}, {"image": codes})
    )
    return item


def apply(i, items, sig, extend):
    row, history = items
    if row["input"]["corner_draw"] != history["input"]["corner_draw"]:
        raise ValueError("Unpaired generation")
    selected = int(extend or history["novel"])
    # As in S279 the early prefix also exercises projection but never enters a novel-only total.
    if not selected and i > 8:
        return {"selected": 0}
    return {
        "selected": selected,
        "entries": {
            m: solve(row["drawings"][m], row["operations"]) for m in draw.train.MODES
        },
    }


def run(root, archive, full, published):
    base = root / screen.STUDY
    if archive != digest(base / "all/done.json"):
        raise ValueError("Screen receipt")
    store.old.base.check(base, "all")
    cfg = read(base / "protocol.json")
    gate = base / "all/panel_swap_gate.csv"
    if cfg["code"] != digest(Path(screen.__file__)) or cfg["spec"] != digest(draw.SPEC):
        raise ValueError("Screen drift")
    tag = {
        "archives": {
            draw.STUDY: cfg["archives"][draw.STUDY],
            "corner_grade": screen.BASE,
        },
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "paired": cfg["paired"],
        "gate": digest(gate),
        "screen": archive,
        "extend": expanded(gate),
        "helpers": signature(
            ("transfer_typed_links", "predict_receiver", "solve_local_seam_graph")
        ),
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: apply(i, items, sig, tag["extend"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
