"""Count repeated intrinsic cap shapes across design-disjoint published cohorts."""

import argparse
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from test_shared_sleeve_reach_families import save
from test_sleeve_curve_witness import front_caps

from sewable.core.pattern import load_garmentcode


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    seen = set()
    families = {}
    normalized = {}
    rows = []
    protocols = []
    for cohort, roster, source in (
        ("replication", a.rep_roster, a.rep_inputs),
        ("independent", a.ind_roster, a.ind_inputs),
    ):
        reg = read(roster / "registration.json")
        manifest = read(source / "input_manifest.json")
        if manifest["registry"] != digest(roster / "registration.json"):
            raise ValueError("Different roster")
        protocols.append(digest(source / "input_manifest.json"))
        for e in manifest["rows"]:
            if e["mode"] != "intact":
                continue
            h, n = e["history"], e["rank"]
            c = reg["cases" if h == "gather" else "published_plain"][n - 1]
            folder = a.dataset.joinpath(*c["gid"].split("__"))
            if folder.name in seen:
                raise ValueError("Repeated design identifier")
            seen.add(folder.name)
            f = source / e["relative"]
            if e["source_sha256"] != digest(f):
                raise ValueError("Changed paper")
            pat = load_garmentcode(read(f))
            arm = (
                10
                * load_yaml(folder / (folder.name + "_body_measurements.yaml"))["body"][
                    "arm_length"
                ]
            )
            roles = front_caps(pat, arm)
            physical = []
            scaled = []
            for side in ("right", "left"):
                addr, frame = roles[side]
                arr = np.r_[frame.chord, frame.coordinates(pat.edge(addr)).ravel()]
                physical.extend(np.rint(arr * 1000).astype(np.int64))
                scaled.extend(np.rint(arr / frame.chord * 1e6).astype(np.int64))
            pk, sk = tuple(physical), tuple(scaled)
            rows.append(
                {
                    "cohort": cohort,
                    "history": h,
                    "rank": n,
                    "physical_profile": families.setdefault(pk, len(families) + 1),
                    "scaled_profile": normalized.setdefault(sk, len(normalized) + 1),
                }
            )
    if len(seen) != 48:
        raise ValueError("Incomplete 48-design audit")
    record_json(
        a.out / "protocol.json",
        {
            "manifests": protocols,
            "code": digest(Path(__file__)),
            "physical_mm": 0.001,
            "scaled_resolution": 0.000001,
        },
    )
    save(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "rep_roster", "rep_inputs", "ind_roster", "ind_inputs", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
