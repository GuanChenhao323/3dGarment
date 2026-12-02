"""Prospective sleeve-width calibration test against a frozen official test roster."""

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from compare_sleeve_width_profiles import SITES
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_cap_placement_prior import classify
from sewable.core.pattern import load_garmentcode
from sleeve_query_geometry import rounded
from test_open_sleeve_intents import BLOCKS, observation_candidates
from test_transverse_sleeve_tape import flat_line, observed_lines, released_task
from transfer_sleeve_width_covariance import fit, infer, records

RULES = (
    "both",
    "absolute",
    "mean",
    "diagonal",
    "covariance_only",
    "full",
    "keep",
    "supplied",
)


def register(a):
    split = (
        a.dataset.parent
        / "GarmentCodeData_v2_official_train_valid_test_data_split.json"
    )
    groups = read(split)
    test_names = Counter(x.split("/")[-1] for x in groups["test"])
    other_names = {
        x.split("/")[-1] for k in ("training", "validation") for x in groups[k]
    }
    if len(set(groups["test"])) != len(groups["test"]):
        raise ValueError("Duplicate official test paths")
    paths = sorted(
        groups["test"],
        key=lambda x: hashlib.sha256(
            ("sleeve-transverse-covariance-test-v1/" + x.split("/")[-1]).encode()
        ).digest(),
    )
    chosen = []
    counts = Counter()
    for ordinal, rel in enumerate(paths[:384], 1):
        batch, body, sid = rel.split("/")
        if body != "default_body":
            raise ValueError("Unexpected body group")
        if test_names[sid] != 1 or sid in other_names:
            counts["ambiguous_design_identifier"] += 1
            continue
        folder = a.dataset / rel
        params = folder / (sid + "_design_params.yaml")
        spec = folder / (sid + "_specification.json")
        if not params.is_file() or not spec.is_file():
            counts["missing_metadata"] += 1
            continue
        design = yaml.safe_load(params.read_text())["design"]
        truth = float(design["sleeve"]["connect_ruffle"]["v"])
        if design["left"]["enable_asym"]["v"] or not 1.0 < truth <= 1.2:
            counts["asymmetry_or_outside_range"] += 1
            continue
        gid = "__".join((batch, body, sid))
        status, meta = classify(a.dataset, gid)
        if status != "eligible":
            counts[status] += 1
            continue
        pat = load_garmentcode(read(spec))
        try:
            flat_line(pat, 0.25)
        except (KeyError, ValueError, IndexError):
            counts["unsupported_stations"] += 1
            continue
        counts["eligible"] += 1
        chosen.append(
            dict(
                ordinal=ordinal,
                gid=gid,
                truth=truth,
                design=meta["design_hash"],
                spec=meta["spec_hash"],
            )
        )
        if len(chosen) == 12:
            break
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "registration.json",
        dict(
            split=digest(split),
            source=digest(Path(__file__)),
            counts=dict(counts),
            cases=chosen,
        ),
    )


def evaluate(a, case, rank, cal, work):
    folder = a.dataset.joinpath(*case["gid"].split("__"))
    sid = folder.name
    truth = case["truth"]
    if (
        digest(folder / (sid + "_specification.json")) != case["spec"]
        or digest(folder / (sid + "_design_params.yaml")) != case["design"]
    ):
        raise ValueError("Changed registered garment")
    actual, repair, grade = released_task(
        case["gid"], folder, truth, work, program_bounds=True
    )
    status = "measured"
    n = 0
    values = {k: None for k in RULES}
    try:
        low, high = observation_candidates(folder, repair(1.2), work, SITES)
        marks = observed_lines(work, folder, sid, actual, SITES, True)
        y = np.array(
            [
                rounded(marks[s]["geo_surface"], 5)
                if marks[s]["geo_surface"] is not None
                else np.nan
                for s in SITES
            ]
        )
        n = int(np.isfinite(y).sum())
        if n != len(y):
            status = "incomplete_registration"
        low, high = (
            np.array([ref[s] for s in SITES], dtype=float) for ref in (low, high)
        )
        for k in RULES[:-2]:
            values[k] = infer(low, high, y, cal, k)
    except (ValueError, KeyError, OSError, RuntimeError, AssertionError) as exc:
        status = type(exc).__name__ + ": " + str(exc)
    values.update(keep=1.2, supplied=truth)
    result = []
    for k, v in values.items():
        rep, edit = grade(v)
        result.append(
            dict(
                rank=rank,
                ordinal=case["ordinal"],
                rule=k,
                truth=truth,
                choice=v,
                available=n,
                measurement=status.split(":")[0],
                repair=rep,
                edit=edit,
                joint=rep * edit,
            )
        )
    return dict(diagnostic=status, rows=result)


def score(a):
    protocol = read(a.out / "registration.json")
    if protocol["source"] != digest(Path(__file__)):
        raise ValueError("Registration code changed")
    data = records(a.reports)
    donors = [v for (b, _), v in data.items() if b in BLOCKS]
    cal = fit(donors)
    if len(donors) != 30 or cal[2] != 30:
        raise ValueError("Expected the original 30 paired donors")
    result = []
    for i, c in enumerate(protocol["cases"], 1):
        if a.pilot and i > 1:
            break
        path = a.out / f"case_{i}.json"
        if not path.exists():
            with TemporaryDirectory(dir=a.out) as tmp:
                trial = evaluate(a, c, i, cal, Path(tmp))
            record_json(
                path,
                dict(
                    registration=digest(a.out / "registration.json"),
                    calibrator=digest(
                        Path(__file__).with_name("transfer_sleeve_width_covariance.py")
                    ),
                    **trial,
                ),
            )
        saved = read(path)
        if (
            saved["registration"] != digest(a.out / "registration.json")
            or saved["calibrator"]
            != digest(Path(__file__).with_name("transfer_sleeve_width_covariance.py"))
            or len(saved["rows"]) != len(RULES)
        ):
            raise ValueError("Mismatched saved trial")
        result.extend(saved["rows"])
    if not a.pilot and result:
        with (a.out / "test_scores.csv").open("x", newline="") as f:
            w = csv.DictWriter(f, result[0])
            w.writeheader()
            w.writerows(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("register", "score"))
    for k in ("dataset", "reports", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    (register if args.phase == "register" else score)(args)
