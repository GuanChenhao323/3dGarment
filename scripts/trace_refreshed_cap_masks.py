"""Paired repair gains, loss and accompanying mask changes on the registered 442 designs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from calibrate_sleeve_repair_harm import statistics
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from trace_factor_repair_transfer import paired_ratio


def run(folder, out):
    official = json.loads((folder / "test.json").read_text())
    cal = json.loads((folder / "calibration.json").read_text())
    if (
        official["calibration"] != digest(folder / "calibration.json")
        or official["selected"] != cal["selected"]
    ):
        raise ValueError("Different frozen calibration")
    cases = {}
    for f in folder.glob("test_rand*.json"):
        r = json.loads(f.read_text())
        triplet = cases.setdefault(r["id"], {})
        if r["view"] in triplet:
            raise ValueError("Duplicate observation")
        triplet[r["view"]] = r
    if len(cases) != 442:
        raise ValueError("Incomplete test set")
    policies = {
        "recompute_3/routed",
        "expand_3/routed",
        *cal["selected"]["0.1"].values(),
    }
    result = {}
    for method in sorted(policies):
        for baseline in ("mixture", "mixture/routed"):
            if any(
                statistics(cases, m) != official["outcomes"][m]
                for m in (baseline, method)
            ):
                raise ValueError("Aggregate disagreement")
            harm = {}
            views = {}
            for view in ("sparse", "broad"):
                strict, recovery, stages = {}, {}, Counter()
                for gid, tr in cases.items():
                    a, b = [statistics({gid: tr}, m) for m in (baseline, method)]
                    harm[gid] = [
                        1,
                        int(b["harm"] > a["harm"]),
                        int(b["harm"] < a["harm"]),
                    ]
                    av, bv = [r["views"][view] for r in (a, b)]
                    strict[gid] = [
                        av["damaged"],
                        int(bv["strict_all"] > av["strict_all"]),
                        int(bv["strict_all"] < av["strict_all"]),
                    ]
                    old, new = [tr[view]["arms"][m] for m in (baseline, method)]
                    lost = set(old["recovered"]) - set(new["recovered"])
                    gain = set(new["recovered"]) - set(old["recovered"])
                    recovery[gid] = [av["broken"], len(gain), len(lost)]
                    for label, seq in (("gain", gain), ("loss", lost)):
                        for i in seq:
                            stages[
                                f"{label}_selected_{int(i in old['selected'])}{int(i in new['selected'])}"
                            ] += 1
                views[view] = {
                    "strict": paired_ratio(strict),
                    "recovered": paired_ratio(recovery),
                    "mask_transitions": dict(stages),
                }
            result[method + " vs " + baseline] = {
                "harm": paired_ratio(harm),
                "views": views,
            }
    record_json(
        out,
        {
            "source": digest(Path(__file__)),
            "test": digest(folder / "test.json"),
            "contrasts": result,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    run(a.run, a.out)
