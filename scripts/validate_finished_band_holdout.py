"""Reserve unseen published sleeve edits and validate the cuff rule on real and controlled targets."""

import argparse
import hashlib
import json
from collections import Counter
from functools import partial
from pathlib import Path

import duckdb
from calibrate_external_sleeve_length import predict
from edit_finished_sleeve_band import RIGHT, band_heights, edit
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from finished_length_feedback import messages, reachable_range
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_generated_aipparel_sleeves import reorigin
from sleeve_length_feedback import decode_feasible_residue, encode
from test_external_sleeve_length_handoffs import MINIMUM_EDITED_REACH_MM, measurements
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def register(a):
    split = a.snapshot / "garmentcodedata_datasplit.json"
    excluded = {
        v["gid"].split("__")[-1]
        for p in a.exclude
        for k in ("cases", "published_plain")
        for v in read(p / "registration.json")[k]
    }
    splits = read(split)
    occurrences = Counter(Path(p).name for paths in splits.values() for p in paths)
    pool = {
        p.split("/")[-1]: p
        for p in splits["test"]
        if "/default_body/" in p
        and Path(p).name not in excluded
        and occurrences[Path(p).name] == 1
    }
    with duckdb.connect(config={"threads": 1}) as db:
        pq = str(a.snapshot / "gcd-mm.parquet")
        ids = db.execute(
            "SELECT idx FROM read_parquet(?) WHERE idx IN (SELECT unnest(?)) GROUP BY idx HAVING count(*) = 1 AND min(edit_instruction) = 'Make the sleeves longer.'",
            [pq, list(pool)],
        ).fetchall()
        ids = sorted(
            (x[0] for x in ids),
            key=lambda x: hashlib.sha256(("native-band-1204" + x).encode()).digest(),
        )
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate official test entry")
        if a.offset < 0:
            raise ValueError("Expected a nonnegative window offset")
        window = ids[a.offset : a.offset + 160]
        designs = {}
        missing = 0
        for sid in window:
            folder = a.data / pool[sid]
            dp = folder / (sid + "_design_params.yaml")
            if not all(
                (folder / (sid + suffix)).is_file()
                for suffix in (
                    "_design_params.yaml",
                    "_body_measurements.yaml",
                    "_specification.json",
                )
            ):
                missing += 1
                continue
            cfg = load_yaml(dp)["design"]
            if (
                cfg["left"]["enable_asym"]["v"]
                or cfg["sleeve"]["cuff"]["type"]["v"] != "CuffBand"
            ):
                continue
            designs[sid] = (cfg, dp)
        originals = (
            dict(
                db.execute(
                    "SELECT idx, pattern FROM read_parquet(?) WHERE idx IN (SELECT unnest(?))",
                    [pq, list(designs)],
                ).fetchall()
            )
            if designs
            else {}
        )
    selected = []
    counts = {"saturated": 0, "other": 0}
    a.out.mkdir(parents=True, exist_ok=True)
    for sid in window:
        if sid not in designs:
            continue
        cfg, dp = designs[sid]
        folder = dp.parent
        bp = folder / (sid + "_body_measurements.yaml")
        npaper = folder / (sid + "_specification.json")
        body = load_yaml(bp)["body"]
        arm = body["arm_length"] * 10
        doc = {
            "pattern": json.loads(originals[sid]),
            "properties": read(npaper)["properties"],
        }
        p = load_garmentcode(doc)
        band = band_heights(p)
        m = measurements(p, arm)
        if not band or not m:
            continue
        cap = arm * cfg["sleeve"]["cuff"]["cuff_len"]["v"]
        group = (
            "saturated"
            if abs(m["right_sleeve_f"][0] - 50) <= 0.2 and cap - band[RIGHT] > 1
            else "other"
        )
        counts[group] += 1
        if len(selected) >= 24 or (not a.first_eligible and counts[group] > 12):
            continue
        rank = len(selected) + 1
        path = a.out / f"source_{rank}.json"
        record_json(path, doc)
        selected.append(
            {
                "rank": rank,
                "gid": pool[sid],
                "group": group,
                "design": digest(dp),
                "body": digest(bp),
                "source": digest(path),
            }
        )
    record_json(
        a.out / "registration.json",
        {
            "official_test_candidates": len(ids),
            "offset": a.offset,
            "first_eligible": a.first_eligible,
            "registration_script": digest(Path(__file__)),
            "inspected": len(window),
            "missing_source": missing,
            "symmetric_band_programs": len(designs),
            "eligible": counts,
            "split": digest(split),
            "excluded_registries": [digest(p / "registration.json") for p in a.exclude],
            "cases": selected,
        },
    )


def grade_case(source, target, arm, cap, train, info, maximum_parameter=None):
    p = load_garmentcode(source)
    q = load_garmentcode(target)
    bh, gh = band_heights(p), band_heights(q)
    m, new = measurements(p, arm), measurements(q, arm)
    if not all((bh, gh, m, new)):
        return [dict(**info, status="target_landmark_unavailable")]
    r = m["right_sleeve_f"][0]
    tr = new["right_sleeve_f"][0]
    band = bh[RIGHT]
    height = gh[RIGHT]
    total = tr + height
    predicted = predict(train, r) + band
    symbol = encode(total, 5, "residue")
    decoded = decode_feasible_residue(symbol, 5, predicted, MINIMUM_EDITED_REACH_MM)
    ref = load_garmentcode(reorigin(target))
    rows = []
    if maximum_parameter is not None:
        lower, upper = reachable_range(
            r, band, m["right_sleeve_f"][1], arm, cap, maximum_parameter
        )
        for label, bits, value in messages(total, lower, upper):
            row = dict(
                **info,
                method=label,
                bits=bits,
                query_rounds=bits - 5 if label == "progressive" else 0,
                lower_mm=lower,
                upper_mm=upper,
                target_finished_mm=total,
                in_range=int(lower - 1e-7 <= total <= upper + 1e-7),
                decoded_mm=value,
            )
            if value is None or value <= 50:
                rows.append(dict(**row, status="unavailable", full=0))
                continue
            out = edit(source, arm, value, cap=cap)
            rows.append(
                dict(**row, error_mm=abs(total - value), **score(reorigin(out), ref))
            )
        return rows
    for budget, amt in (("exact", total), ("five", decoded)):
        for method, lim in (
            ("fixed_band", None),
            ("unlimited_band_first", None),
            ("default_limit", 0.1 * arm),
            ("authored_limit", cap),
        ):
            both = None
            if method == "unlimited_band_first" and r <= 50.2 and amt > 50:
                both = (50, amt - 50)
            if amt <= 50 and lim is not None:
                rows.append(
                    dict(
                        **info,
                        budget=budget,
                        method=method,
                        status="unattainable_total",
                        full=0,
                    )
                )
                continue
            out = edit(source, arm, amt, cap=lim, split=both)
            obs = load_garmentcode(out)
            oband = band_heights(obs)[RIGHT]
            orr = measurements(obs, arm)["right_sleeve_f"][0]
            rows.append(
                dict(
                    **info,
                    budget=budget,
                    method=method,
                    declared_band_limit_mm=cap,
                    default_limit_mm=0.1 * arm,
                    source_main_mm=r,
                    source_band_mm=band,
                    target_main_mm=tr,
                    target_band_mm=height,
                    target_finished_mm=total,
                    symbol=symbol,
                    decoded_mm=amt,
                    main_mm=orr,
                    band_mm=oband,
                    **score(reorigin(out), ref),
                )
            )
    return rows


def grade(a):
    reg = read(a.out / "registration.json")
    train = read(
        Path(__file__).resolve().parents[1]
        / "reports/external_length_instruction_calibration.json"
    )["parameters"]
    ids = [c["gid"].split("/")[-1] for c in reg["cases"]]
    with duckdb.connect(config={"threads": 1}) as db:
        edited = dict(
            db.execute(
                "SELECT idx, edited_pattern FROM read_parquet(?) WHERE idx IN (SELECT unnest(?))",
                [str(a.snapshot / "gcd-mm.parquet"), ids],
            ).fetchall()
        )
    rows = []
    for c in reg["cases"]:
        rank = c["rank"]
        folder = a.data / c["gid"]
        sid = folder.name
        dp = folder / (sid + "_design_params.yaml")
        bp = folder / (sid + "_body_measurements.yaml")
        sp = a.out / f"source_{rank}.json"
        if any(
            digest(p) != c[k] for p, k in ((dp, "design"), (bp, "body"), (sp, "source"))
        ):
            raise ValueError("Changed registered input")
        cfg = load_yaml(dp)["design"]
        arm = 10 * load_yaml(bp)["body"]["arm_length"]
        cap = arm * cfg["sleeve"]["cuff"]["cuff_len"]["v"]
        bound = cfg["sleeve"]["length"]["range"][1] if a.progressive else None
        orig = read(sp)
        meta = {"rank": rank, "group": c["group"]}
        rows += grade_case(
            orig,
            {"pattern": json.loads(edited[sid]), "properties": orig["properties"]},
            arm,
            cap,
            train,
            dict(**meta, intervention="published"),
            bound,
        )
        gid = c["gid"].replace("/", "__")
        leaf = cfg["sleeve"]["length"]
        p0, upper = leaf["range"]
        draft = partial(native_spec, gid, folder, None)
        original = draft(length_multiplier=p0 / leaf["v"])
        pat = load_garmentcode(original)
        bands = band_heights(pat)
        ms = measurements(pat, arm)
        if not ms or not bands:
            rows.append(
                dict(
                    **meta,
                    intervention="native_family",
                    status="source_landmark_unavailable",
                )
            )
            continue
        slope = max(v[1] for v in ms.values()) - 0.7 * arm
        stop = min(upper, cap / (0.7 * arm), 50 / slope if slope > 0 else upper)
        if stop <= p0 or 0.6 * (stop - p0) * 0.7 * arm <= 6:
            rows.append(
                dict(
                    **meta,
                    intervention="native_family",
                    status="insufficient_separation",
                )
            )
            continue
        for name, p in (
            ("low_a", p0 + 0.25 * (stop - p0)),
            ("low_b", p0 + 0.85 * (stop - p0)),
            ("cross", p0 + 0.8 * (upper - p0)),
        ):
            rows += grade_case(
                original,
                draft(length_multiplier=p / leaf["v"]),
                arm,
                cap,
                train,
                dict(**meta, intervention=name),
                bound,
            )
    save(a.out / ("range_feedback.csv" if a.progressive else "scores.csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("register", "grade"))
    for k in ("data", "snapshot", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--exclude", nargs="+", type=Path, default=[])
    p.add_argument(
        "--progressive",
        action="store_true",
        help="Score legal-range finished-length feedback",
    )
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--first-eligible", action="store_true")
    a = p.parse_args()
    (register if a.stage == "register" else grade)(a)
