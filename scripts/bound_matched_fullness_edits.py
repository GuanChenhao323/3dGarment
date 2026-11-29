"""Lower bounds for any flat-only output on pairs with different native edit targets."""

import argparse
import json
from pathlib import Path

import numpy as np

from edit_matched_cap_intents import decode
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import native_draft
from probe_program_cap_ambiguity import canonical
from score_repair_geometry import samples
from transfer_sleeve_witnesses import cap_edges


def read(path):
    return json.loads(path.read_text())


def run(a):
    edit = read(a.edits / "summary.json")
    if read(a.edits / "protocol.json")["inputs"] != digest(a.cohort / "summary.json"):
        raise ValueError("Different donor cohort")
    rows = {}
    for file in sorted(a.edits.glob("rand*.json")):
        rec = read(file)
        if "excluded" in rec:
            continue
        row = read(a.cohort / file.name)
        exact = any(c["condition"] == "bilateral" and c["mask"] == "all_caps"
                    and c["same_flat_input"] for c in row["cases"])
        if not exact or row["id"] != rec["id"]:
            raise ValueError("Flat inputs differ or design IDs disagree")
        coords, lengths = [], []
        for factor in (1.20 * 1.10, 1.10):
            target, _ = native_draft(row, a.dataset, factor)
            pattern, _ = decode(target)
            caps = cap_edges(canonical(target))
            lengths.append([pattern.edge(caps[key][0]).length() for key in sorted(caps)])
            coords.append(samples(pattern))
        # Triangle inequality for maximum cap-length error and mean boundary distance.
        bound = float(np.max(np.abs(np.subtract(*lengths))) / 2)
        outline = float(np.linalg.norm(np.subtract(*coords), axis=1).mean() / 2)
        rows[row["id"]] = {"gathered_lengths_mm": lengths[0], "plain_lengths_mm": lengths[1],
                           "half_max_difference_mm": bound, "half_mean_outline_mm": outline}
    if len(rows) != edit["outcomes"]["placement"]["eligible"]:
        raise ValueError("Incomplete set of native target pairs")
    distances = [r["half_max_difference_mm"] for r in rows.values()]
    record_json(a.out, {
        "source": digest(Path(__file__)), "edits": digest(a.edits / "summary.json"),
        "n": len(rows), "incompatible_at_3mm": sum(x > 3 for x in distances),
        "min_median_max_mm": np.percentile(distances, [0, 50, 100]).tolist(), "rows": rows,
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cohort", "edits", "dataset", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
