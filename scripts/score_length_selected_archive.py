"""Select the archived precision from the available torso length at both ends of a handoff."""

import argparse
import csv
import math
from pathlib import Path

from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from test_paired_archive_histories import lengths

from sewable.core.pattern import load_garmentcode


def bits(pattern):
    longest = max(t for _, t in lengths(pattern))
    return max(3, math.ceil(math.log2(1 + 0.11 * longest / 3))), longest


def run(dataset, study, frozen, out):
    cases = read(study / "registration.json")["cases"]
    with frozen.open(newline="") as f:
        ref = {
            (int(r["rank"]), r["history"], r["receipt"], r["method"]): r
            for r in csv.DictReader(f)
        }
    results = []
    for rank, c in enumerate(cases, 1):
        gid = c["gid"]
        folder = dataset.joinpath(*gid.split("__"))
        stem = folder.name
        if any(
            digest(folder / (stem + ext)) != c[k]
            for k, ext in (
                ("design", "_design_params.yaml"),
                ("spec", "_specification.json"),
            )
        ):
            raise ValueError("Registered design changed")
        schedule = {
            h: bits(load_garmentcode(native_spec(gid, folder, q)))
            for h, q in (("plain", 1.0), ("gather", c["truth"]))
        }
        for source, (width, torso) in schedule.items():
            for receipt, (received, rx) in schedule.items():
                # No width header. Count an independently decoded mismatch as failure even if keeping would help.
                method = f"reserved{width}"
                key = (rank, source, receipt)
                if (*key, method) not in ref:
                    raise ValueError("Required width not available in frozen sweep")
                row = ref[(*key, method)]
                results.append(
                    {
                        "rank": rank,
                        "history": source,
                        "receipt": receipt,
                        "bits": width,
                        "receiver_bits": received,
                        "source_torso_mm": torso,
                        "receiver_torso_mm": rx,
                        "matched": int(width == received),
                        "supported": int(row["symbol"] != "-2"),
                        "kept": int(row["kept"]) if width == received else "",
                        "joint": int(
                            width == received
                            and row["symbol"] != "-2"
                            and int(row["joint"])
                        ),
                        "fixed4": ref[(*key, "reserved4")]["joint"],
                        "fixed5": ref[(*key, "reserved5")]["joint"],
                    }
                )
    if len(results) != 4 * len(cases):
        raise ValueError("Incomplete handoff")
    with out.open("x", newline="") as f:
        writer = csv.DictWriter(f, results[0])
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "frozen", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.dataset, a.study, a.frozen, a.out)
