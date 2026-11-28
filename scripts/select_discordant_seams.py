"""Select downstream mechanism cases from 2D outcomes before reading their 3D drapes."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def stratum(garment, seam):
    raw_pass = seam["before_status"] in ("pass", "warn")
    if seam["truth"] == "seam_equal" and seam["injected"] and not raw_pass:
        question = "correct_equal"
    elif seam["truth"] == "gather" and raw_pass:
        question = "preserve_gather"
    else:
        return None
    passed = {}
    for arm in ("model", "length"):
        if garment[arm]["accepted"]:
            status = seam[arm]["candidate_status"]
            if status not in ("pass", "warn", "fail"):
                return None
            passed[arm] = status in ("pass", "warn")
        else:
            passed[arm] = raw_pass
    if passed["model"] == passed["length"]:
        return None
    return question + ("_model" if passed["model"] else "_length")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("trace", "pilot-ids", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    excluded = set(args.pilot_ids.read_text().splitlines())
    counts, chosen = Counter(), Counter()
    cases = []
    with args.trace.open() as stream:
        for row in map(json.loads, stream):
            gid = row["id"].split(":")[0]
            if gid in excluded or not gid.startswith("garments_5000_0__default_body__"):
                continue
            candidates = []
            for seam in row["seams"]:
                group = stratum(row["garment"], seam)
                if group:
                    counts[group] += 1
                    candidates.append((group, seam))
            # Give the rare length-favouring strata first choice within each garment.
            candidates.sort(key=lambda v: (v[0].endswith("_model"), v[0], v[1]["pair"]))
            for group, seam in candidates:
                if chosen[group] < 2:
                    cases.append({"id": gid, "record": row["id"], "group": group, "seam": seam})
                    chosen[group] += 1
                    break
    if not cases or len(set(c["id"] for c in cases)) != len(cases):
        raise ValueError("Empty or duplicate downstream selection")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "selection.json").open("x") as stream:
        json.dump(
            {
                "trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
                "eligible_seams": dict(counts),
                "selected_garments": dict(chosen),
                "cases": cases,
            },
            stream,
            indent=2,
        )
    with (args.out / "ids.txt").open("x") as stream:
        stream.writelines(c["id"] + "\n" for c in cases)


if __name__ == "__main__":
    main()
