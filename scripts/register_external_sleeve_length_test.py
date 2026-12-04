"""Register a balanced official AIpparel test set for longer-sleeve edits using only original-source metadata."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml


def run(a):
    parent = a.previous / "registration.json"
    prev = read(parent)
    if (
        prev["start_after"] != 2699
        or len(prev["cases"]) + len(prev["published_plain"]) != 200
    ):
        raise ValueError("Expected previous window")
    seen = {c["gid"].split("__")[-1] for c in prev["cases"] + prev["published_plain"]}
    excluded_registries = []
    for directory in a.exclude:
        additional = directory / "registration.json"
        prior = read(additional)
        if prior.get("parent") != digest(parent) or prior["protocol"] != digest(
            directory / "protocol.json"
        ):
            raise ValueError(
                "Excluded roster must be registered against the same source window"
            )
        ids = [
            c["gid"].split("__")[-1] for c in prior["cases"] + prior["published_plain"]
        ]
        if len(ids) != len(set(ids)) or set(ids) & seen:
            raise ValueError("Expected distinct previous rosters")
        seen.update(ids)
        excluded_registries.append(digest(additional))
    sf = a.snapshot / "garmentcodedata_datasplit.json"
    by_id = defaultdict(list)
    for split, entries in read(sf).items():
        for x in entries:
            by_id[Path(x).name].append((split, x))
    db = duckdb.connect(config={"threads": 1})
    records = db.execute(
        "select file_row_number,idx,edit_instruction from read_parquet(?,file_row_number=true) order by file_row_number",
        [str(a.snapshot / "gcd-mm.parquet")],
    ).fetchall()
    counts = Counter(k for _, k, _ in records)
    test = [
        (i, k, by_id[k][0][1])
        for i, k, t in records
        if t == "Make the sleeves longer."
        and counts[k] == 1
        and len(by_id[k]) == 1
        and by_id[k][0][0] == "test"
        and k not in seen
    ]
    exposure = {}
    if a.train is not None:
        expected = read(a.frozen_reference)["training"]
        wanted = {record[1] for record in test}
        exposed = set()
        sha = hashlib.sha256()
        training_records = 0
        with a.train.open("rb") as stream:
            for line in stream:
                sha.update(line)
                sid = json.loads(line)["garment_id"].split("__")[-1]
                if sid in wanted:
                    exposed.add(sid)
                training_records += 1
        if sha.hexdigest() != expected:
            raise ValueError("Training records differ from the frozen model comparison")
        test = [row for row in test if row[1] not in exposed]
        exposure = {
            "training_sha256": expected,
            "training_records": training_records,
            "before_training_exclusion": len(wanted),
            "excluded_training_designs": len(exposed),
            "eligibility_training": "No occurrence of the design suffix on any body in the actual fine-tuning records",
            "frozen_reference": digest(a.frozen_reference),
        }
    groups = {"plain": [], "gather": []}
    tally = Counter()
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "parent": digest(parent),
            "external_split": digest(sf),
            "additional_excluded_registries": excluded_registries,
            "prior_designs": len(seen),
            **exposure,
            "order": "external parquet file row; first twelve per source class, or all eligible if exhausted; exclude every design in the registered earlier rosters",
            "eligibility": "published original inputs, default body, bilateral sleeve program, four named panels, q in [1,1.2]; no edited geometry, source agreement or pass-status checks",
        },
    )
    for row, k, path in test:
        f = a.dataset / path
        if len(Path(path).parts) != 3 or f.parent.name != "default_body":
            tally["other_body"] += 1
            continue
        design = f / (k + "_design_params.yaml")
        spec = f / (k + "_specification.json")
        if not design.is_file() or not spec.is_file():
            tally["missing_inputs"] += 1
            continue
        d = load_yaml(design)["design"]
        q = float(d["sleeve"]["connect_ruffle"]["v"])
        if d["left"]["enable_asym"]["v"] or not 1 <= q <= 1.2:
            tally["asymmetric_or_outside"] += 1
            continue
        h = "plain" if q == 1 else "gather"
        if len(groups[h]) >= 12:
            tally["class_full"] += 1
            continue
        panels = read(spec)["pattern"]["panels"]
        if not all(
            f"{s}_sleeve_{piece}" in panels
            for s in ("left", "right")
            for piece in ("b", "f")
        ):
            tally["missing_sleeve"] += 1
            continue
        groups[h].append(
            {
                "ordinal": row,
                "gid": "__".join(Path(path).parts),
                "truth": q,
                "spec": digest(spec),
                "design": digest(design),
            }
        )
        tally[h] += 1
        if all(len(v) == 12 for v in groups.values()):
            break
    record_json(
        a.out / "registration.json",
        {
            "protocol": digest(a.out / "protocol.json"),
            "parent": digest(parent),
            "cases": groups["gather"],
            "published_plain": groups["plain"],
            "test_candidates": len(test),
            "screened": sum(tally.values()),
            "counts": dict(tally),
        },
    )
    print(dict(tally), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "snapshot", "previous", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--exclude",
        action="append",
        type=Path,
        default=[],
        help="Additional registered external cohort to exclude",
    )
    p.add_argument("--train", type=Path)
    p.add_argument("--frozen-reference", type=Path)
    a = p.parse_args()
    if (a.train is None) != (a.frozen_reference is None):
        p.error("Pass --train and --frozen-reference together")
    run(a)
