"""Rank incoming cuts for one source-class question using only executable alternatives."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from adaptive_sleeve_handoff import arcs, width
from bound_pattern_contour_distance import edge_bounds
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from semantic_sleeve_edit import emphasize
from sleeve_source_seam_measurements import calibrated_class
from test_external_sleeve_captions import roster
from test_published_sleeves_frozen_v2 import interpreted_messages
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def separation(paths):
    a, b = [load_garmentcode(read(p)) for p in paths]
    low = high = 0.0
    for side in ("right", "left"):
        for half in ("f", "b"):
            key = f"{side}_sleeve_{half}"
            p, q = a.panels[key], b.panels[key]
            if not np.array_equal(p.endpoints, q.endpoints):
                raise ValueError(
                    "Class-dependent topology requires a different distance"
                )
            for e, f in zip(p.edges, q.edges, strict=True):
                lower, upper = edge_bounds(e, f, 0.25, low)
                low, high = max(low, lower), max(high, upper)
    return low, high


def probe(inc, arm, tmp):
    p = load_garmentcode(read(inc))
    bits = width(arcs(p))
    cuts = []
    edits = []
    for cls in (False, True):
        msg = {k: v for k, _, v in interpreted_messages([], None, p, cls, bits)}[
            "bit_received_ratio"
        ]
        repaired = tmp / f"repair_{cls}.json"
        edited = tmp / f"edit_{cls}.json"
        repair(inc, msg, arm, repaired, consistent=False)
        emphasize(repaired, arm, edited, cls)
        cuts.append(repaired)
        edits.append(edited)
    cut_lo, cut_hi = separation(cuts)
    edit_lo, edit_hi = separation(edits)
    return {
        "ruler": int(calibrated_class(p, 0.1)),
        "cut_low": cut_lo,
        "cut_high": cut_hi,
        "edit_low": edit_lo,
        "edit_high": edit_hi,
        "sensitivity": max(cut_lo, edit_lo),
        "tie": digest(inc),
    }


def run(a):
    with (a.captions / "decisions.csv").open() as f:
        decisions = {
            (int(r["rank"]), r["history"]): float(r["description"])
            for r in csv.DictReader(f)
            if r["group"] == "test"
        }
    rows = []
    for block, n, h, c, substitute in roster(a):
        if n > a.ranks:
            continue
        folder = a.dataset.joinpath(*c["gid"].split("__"))
        sid = folder.name
        source = folder / (sid + "_specification.json")
        assert digest(source) == c["spec"]
        arm = (
            10
            * load_yaml(folder / (sid + "_body_measurements.yaml"))["body"][
                "arm_length"
            ]
        )
        # This independent condition assignment is used only for the one-handoff sensitivity check.
        use_swap = hashlib.sha256(("one-receipt-v1/" + sid).encode()).digest()[0] % 2
        for flag, cond in enumerate(("intact", "substituted")):
            with TemporaryDirectory(dir=a.out) as td:
                tmp = Path(td)
                inc = source
                if flag:
                    inc = tmp / "incoming.json"
                    inc.write_text(
                        json.dumps(native_spec(c["gid"], folder, substitute))
                    )
                result = probe(inc, arm, tmp)
            margin = decisions[n, h]
            rows.append(
                dict(
                    block=block,
                    rank=n,
                    history=h,
                    condition=cond,
                    keep_one=int(flag == use_swap),
                    text_conflict=int((margin > 0) != result["ruler"]),
                    signed_conflict=(1 - 2 * result["ruler"]) * margin,
                    **result,
                )
            )
    assert len(rows) == 4 * a.ranks
    save(a.out / f"priority{a.ranks}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "first", "second", "captions", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--ranks", type=int, choices=(1, 24), default=24)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    run(a)
