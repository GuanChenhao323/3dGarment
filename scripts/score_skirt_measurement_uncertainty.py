"""Certify two-candidate skirt decisions under bounded errors in target length and height."""

import argparse
from itertools import product
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from replay_skirt_candidate_drapes import choose
from resolve_sleeve_from_drape import save


def run(study, out):
    registration = study / "protocol.json"
    summary = {}
    traces = []
    for gid in read(registration)["ids"]:
        record = read(study/gid.split("__")[-1]/"scores.json")
        candidates = record["candidates"]
        for row in record["rows"]:
            observed = row["observed"]
            for rel, mm in ((0,0), (.02,0), (.05,0), (0,10), (.02,10), (.05,10)):
                bounds = (float(rel), float(mm))
                for rule, keys in (("draped_length", ["length_mm"]), ("draped_height", ["height_mm"]),
                                   ("draped_both", ["length_mm", "height_mm"])):
                    # The difference of squared distances is affine in an observation.
                    # Its extrema on the uncertainty rectangle therefore occur at corners.
                    good = bool(observed and row["joint"][rule])
                    if good:
                        for sx, sy in product((-1,1), repeat=2):
                            shifted = {"length_mm": observed["length_mm"]*(1+sx*rel),
                                       "height_mm": observed["height_mm"]+sy*mm}
                            good = good and choose(candidates, shifted, keys) == row["truth"]
                    counts = summary.setdefault(str(bounds), {}).setdefault(rule, {"total": 0, "robust_joint": 0})
                    counts["total"] += 1
                    counts["robust_joint"] += int(good)
                    traces.append({"id": gid, "truth": row["truth"], "repeat": row["repeat"],
                                   "relative_length": rel, "height_mm": mm, "rule": rule, "robust_joint": good})
    save(out, {"registration": digest(registration), "source": digest(Path(__file__)), "summary": summary, "rows": traces})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.study, args.out)
