"""Compare an error-calibrated keep decision with the point estimate on the same cuts."""

import argparse
import csv
import math
from pathlib import Path

from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from probe_program_cap_ambiguity import canonical
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from transfer_sleeve_witnesses import cap_edges


def run(dataset, reports, study, actions, out):
    cal = [
        r
        for r in table(reports / "cap_width_covariance_transfer.csv")
        if r["rule"] == "diagonal"
        and r["split"] == "leave_block_out"
        and r["absolute_error"]
    ]
    if len(cal) != 30:
        raise ValueError("Changed cross-fitted calibration roster")
    errors = sorted(float(x["absolute_error"]) for x in cal)
    radius = errors[math.ceil(0.90 * (len(errors) + 1)) - 1]
    rows = table(actions)
    lookup = {(int(x["rank"]), x["receipt"], x["policy"]): x for x in rows}
    if len(lookup) != len(rows):
        raise ValueError("Nonunique action")
    result = []
    for rank, c in enumerate(read(study / "registration.json")["cases"], 1):
        gid, truth = c["gid"], c["truth"]
        folder = dataset.joinpath(*gid.split("__"))
        for label, factor in (
            ("released", None),
            ("native_intact", truth),
            ("equalized", 1.0),
            ("excess", 1.2),
        ):
            spec = (
                read(folder / (folder.name + "_specification.json"))
                if factor is None
                else native_spec(gid, folder, factor)
            )
            pat = load_garmentcode(spec)
            lens = [
                (pat.edge(s).length(), pat.edge(t).length())
                for s, t in cap_edges(canonical(pat)).values()
            ]
            if len(lens) != 4:
                raise ValueError("Different cap topology")
            low = max(1.0, max((l - 3) / t for l, t in lens))
            high = min(1.2, min((l + 3) / t for l, t in lens))
            raw = lookup[rank, label, "diagonal"]
            q = float(raw["choice"])
            for policy, delta in (("three_mm", 0.0), ("calibrated", radius)):
                retain = max(low, q - delta) <= min(high, q + delta)
                selected = lookup[rank, label, "keep"] if retain else raw
                if policy == "three_mm":
                    ref = lookup[rank, label, "diagonal_gate"]
                    if int(ref["kept"]) != retain or any(
                        ref[k] != selected[k] for k in ("repair", "edit", "joint")
                    ):
                        raise ValueError(
                            "Failed to reproduce original action selection"
                        )
                result.append(
                    dict(
                        rank=rank,
                        receipt=label,
                        policy=policy,
                        truth=truth,
                        choice=q,
                        error_radius=delta,
                        keep_low=low,
                        keep_high=high,
                        kept=int(retain),
                        repair=selected["repair"],
                        edit=selected["edit"],
                        joint=selected["joint"],
                    )
                )
    with out.open("x", newline="") as f:
        w = csv.DictWriter(f, result[0])
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "reports", "study", "actions", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
