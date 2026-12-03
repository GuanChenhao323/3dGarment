"""Register a fixed official-test window by authored setting and sleeve structure, without testing length excess."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from archived_sleeve_ratio import joins
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml

from sewable.core.pattern import load_garmentcode


def run(a):
    previous = a.previous / "registration.json"
    last = read(previous)
    split = (
        a.dataset.parent
        / "GarmentCodeData_v2_official_train_valid_test_data_split.json"
    )
    if (
        last["start_after"] != 2467
        or len(last["cases"]) != 12
        or last["split"] != digest(split)
    ):
        raise ValueError("Expected the preceding calibration-confirmation roster")
    start = last["start_after"] + last["screened"]
    roster = sorted(
        read(split)["test"],
        key=lambda x: hashlib.sha256(
            ("sleeve-transverse-covariance-test-v1/" + x.split("/")[-1]).encode()
        ).digest(),
    )
    counts = Counter(x.split("/")[-1] for x in roster)
    if (
        start != 2699
        or len(roster) < start + 1200
        or any(
            "__".join(roster[c["ordinal"] - 1].split("/")) != c["gid"]
            for c in last["cases"]
        )
    ):
        raise ValueError("Official test ordering changed")
    a.out.mkdir(parents=True, exist_ok=True)
    proto = a.out / "protocol.json"
    record_json(
        proto,
        {
            "parent": digest(previous),
            "split": digest(split),
            "code": digest(Path(__file__)),
            "first": start + 1,
            "count": 1200,
            "inclusion": "declared bilateral plain or gather through 1.20 and four supported sleeve/torso interfaces; no sign, magnitude or station filtering",
            "primary": "entire registered designs passing both tasks on all four handoffs, unsupported predictions stay in denominator",
        },
    )
    reasons = Counter()
    cases = []
    plain = []
    for n, path in enumerate(roster[start : start + 1200], start + 1):
        batch, body, sid = path.split("/")
        if body != "default_body":
            raise ValueError("Unexpected official-test body")
        if counts[sid] != 1:
            reasons["duplicated_identifier"] += 1
            continue
        f = a.dataset / path
        params = f / (sid + "_design_params.yaml")
        spec = f / (sid + "_specification.json")
        if not params.is_file() or not spec.is_file():
            reasons["missing"] += 1
            continue
        design = load_yaml(params)["design"]
        if design["left"]["enable_asym"]["v"]:
            reasons["asymmetric"] += 1
            continue
        q = float(design["sleeve"]["connect_ruffle"]["v"])
        if not 1 <= q <= 1.2:
            reasons["outside_declared_range"] += 1
            continue
        pattern = load_garmentcode(read(spec))
        if not {
            "right_sleeve_f",
            "right_sleeve_b",
            "left_sleeve_f",
            "left_sleeve_b",
        }.issubset(pattern.panels):
            reasons["absent_sleeve_panels"] += 1
            continue
        try:
            caps = joins(pattern)[1]
        except (KeyError, IndexError, ValueError):
            reasons["missing_four_interfaces"] += 1
            continue
        if any(
            pattern.edge(s).kind not in ("line", "quadratic", "cubic")
            or pattern.edge(t).length() <= 0
            for s, t in caps.values()
        ):
            reasons["unsupported_curve"] += 1
            continue
        category = "plain" if q == 1 else "gather"
        reasons[category] += 1
        (plain if q == 1 else cases).append(
            {
                "gid": f"{batch}__{body}__{sid}",
                "ordinal": n,
                "truth": q,
                "design": digest(params),
                "spec": digest(spec),
            }
        )
    if sum(reasons.values()) != 1200:
        raise ValueError("Incomplete screening")
    record_json(
        a.out / "registration.json",
        {
            "protocol": digest(proto),
            "split": digest(split),
            "start_after": start,
            "screened": 1200,
            "counts": dict(reasons),
            "cases": cases,
            "published_plain": plain,
        },
    )
    print(dict(reasons), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "previous", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
