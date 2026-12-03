"""Register the next disjoint official-test designs for the frozen receipt policies."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import test_sleeve_receipt_direction as receipt
import test_unseen_sleeve_covariance as scoring
import yaml
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_cap_placement_prior import classify
from test_transverse_sleeve_tape import flat_line

from sewable.core.pattern import load_garmentcode


def register(
    dataset,
    previous,
    out,
    *,
    continuation=False,
    archive_extension=False,
    plain_symbol=False,
    edit_family=False,
    calibration_confirmation=False,
):
    split = (
        dataset.parent / "GarmentCodeData_v2_official_train_valid_test_data_split.json"
    )
    parent = previous / "registration.json"
    old = read(parent)
    target_count = 12 if continuation or edit_family or calibration_confirmation else 24
    if (
        sum(
            (
                continuation,
                archive_extension,
                plain_symbol,
                edit_family,
                calibration_confirmation,
            )
        )
        > 1
    ):
        raise ValueError("Choose one extension protocol")
    expected = 8 if archive_extension else (24 if continuation or plain_symbol else 12)
    if edit_family:
        expected = 17
        if old["start_after"] != 1567 or old["screened"] != 600:
            raise ValueError("Expected complete previous official screening window")
    if calibration_confirmation:
        expected = 7
        if old["start_after"] != 2167 or old["screened"] != 300:
            raise ValueError("Expected complete first three-request window")
    if old["split"] != digest(split) or len(old["cases"]) != expected:
        raise ValueError("Changed starting registration")
    groups = read(split)
    paths = sorted(
        groups["test"],
        key=lambda x: hashlib.sha256(
            ("sleeve-transverse-covariance-test-v1/" + x.split("/")[-1]).encode()
        ).digest(),
    )
    last = max(c["ordinal"] for c in old["cases"])
    if plain_symbol and old["start_after"] != 983:
        raise ValueError("Expected the first balanced archive block")
    if archive_extension or plain_symbol or edit_family or calibration_confirmation:
        last = max(last, old["start_after"] + old["screened"])
    if any(
        "__".join(paths[c["ordinal"] - 1].split("/")) != c["gid"] for c in old["cases"]
    ):
        raise ValueError("Official test ordering changed")
    counts = Counter(x.split("/")[-1] for x in paths)
    forbidden = {
        x.split("/")[-1] for k in ("training", "validation") for x in groups[k]
    }
    seen = Counter()
    cases = []
    for ordinal, path in enumerate(
        paths[last : last + (300 if continuation or edit_family else 600)], last + 1
    ):
        batch, body, sid = path.split("/")
        if body != "default_body":
            raise ValueError("Unexpected official-test body")
        if counts[sid] != 1 or sid in forbidden:
            seen["ambiguous_design_identifier"] += 1
            continue
        folder = dataset / path
        params = folder / (sid + "_design_params.yaml")
        pattern = folder / (sid + "_specification.json")
        if not params.is_file() or not pattern.is_file():
            seen["missing_metadata"] += 1
            continue
        design = yaml.safe_load(params.read_text())["design"]
        truth = float(design["sleeve"]["connect_ruffle"]["v"])
        if design["left"]["enable_asym"]["v"] or not 1 < truth <= 1.2:
            seen["asymmetry_or_outside_range"] += 1
            continue
        gid = f"{batch}__{body}__{sid}"
        status, meta = classify(dataset, gid)
        if status != "eligible":
            seen[status] += 1
            continue
        try:
            flat_line(load_garmentcode(read(pattern)), 0.25)
        except (KeyError, ValueError, IndexError):
            seen["unsupported_stations"] += 1
            continue
        seen["eligible"] += 1
        cases.append(
            {
                "gid": gid,
                "ordinal": ordinal,
                "truth": truth,
                "design": meta["design_hash"],
                "spec": meta["spec_hash"],
            }
        )
        if len(cases) == target_count:
            break
    if {c["gid"] for c in cases} & {c["gid"] for c in old["cases"]}:
        raise ValueError("Confirmation overlaps original design")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "registration.json",
        {
            "parent": digest(parent),
            "split": digest(split),
            "selector": digest(Path(__file__)),
            "source": digest(Path(scoring.__file__)),
            "receipt": digest(Path(receipt.__file__)),
            "start_after": last,
            "screened": sum(seen.values()),
            "counts": dict(seen),
            "cases": cases,
        },
    )
    print("screened", sum(seen.values()), "eligible", len(cases), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset", "previous", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--continuation",
        action="store_true",
        help="Take the next twelve after the 24-design block, screening at most 300 entries",
    )
    p.add_argument(
        "--archive-extension",
        action="store_true",
        help="Register up to 24 designs after the entire third screening window",
    )
    p.add_argument(
        "--plain-symbol",
        action="store_true",
        help="Screen the next untouched official block after the balanced archive study",
    )
    p.add_argument(
        "--edit-family",
        action="store_true",
        help="Register the first twelve eligible designs of the next 300 for frozen excess edits",
    )
    p.add_argument(
        "--calibration-confirmation",
        action="store_true",
        help="Take the first twelve eligible after the entire 7-design edit-family window, screening at most 600 entries",
    )
    register(**vars(p.parse_args()))
