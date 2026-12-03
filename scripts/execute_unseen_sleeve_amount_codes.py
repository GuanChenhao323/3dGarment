"""Execute each precomputed decoding on receipts outside the calibrated alteration family."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from test_partial_sleeve_amount_handoffs import grade
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save
from test_sleeve_amount_list_code import measure

from sewable.core.pattern import load_garmentcode


def run(a):
    with a.decoded.open() as stream:
        by_rank = {}
        for row in csv.DictReader(stream):
            if row["condition"] == "three_quarters" and row["history"] == "gather":
                by_rank.setdefault(int(row["rank"]), []).append(row)
    rows = []
    for n, history, case, _ in roster(a):
        if history != "gather" or n > a.ranks:
            continue
        gid, q = case["gid"], case["truth"]
        folder = a.dataset.joinpath(*gid.split("__"))
        src = folder / (folder.name + "_specification.json")
        assert digest(src) == case["spec"]
        ref = load_garmentcode(read(src))
        arm = (
            10
            * load_yaml(folder / (folder.name + "_body_measurements.yaml"))["body"][
                "arm_length"
            ]
        )
        native = load_garmentcode(native_spec(gid, folder, q))
        target = load_garmentcode(native_spec(gid, folder, min(1.20, q + 0.05)))
        receipt = native_spec(gid, folder, 1 + 0.75 * (q - 1))
        ratio, width = measure(receipt)
        policies = []
        raw = by_rank[n]
        assert len(raw) == len({r["method"] for r in raw}) == 8
        for r in raw:
            assert (
                int(r["supported"])
                and width == int(r["width"])
                and abs(float(r["received_ratio"]) - ratio) < 1e-8
            )
            z = int(r["decoded"])
            policies.append(
                {
                    "method": r["method"],
                    "width": width,
                    "selected": int(z != 0),
                    "message": format(z, f"0{width}b"),
                    "exact": int(r["exact"]),
                    "ask": int(r["ask"]),
                    "bits": int(r["bits"]),
                }
            )
        with TemporaryDirectory(dir=a.out) as td:
            inc = Path(td) / "receipt.json"
            inc.write_text(json.dumps(receipt))
            rows.extend(
                dict(rank=n, **r)
                for r in grade(inc, policies, arm, ref, native, target, Path(td))
            )
    assert len(rows) == 8 * a.ranks
    save(a.out / f"unseen_cad{a.ranks}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "study", "decoded", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ranks", type=int, choices=(2, 41), default=41)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)
