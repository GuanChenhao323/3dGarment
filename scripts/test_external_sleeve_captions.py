"""Test a previously fitted caption reader on two disjoint official GCD-MM test cohorts."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from execute_published_sleeve_photo_decisions import execute
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from test_published_sleeve_captions import run as classify
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def roster(a):
    for block, registry in enumerate((a.first, a.second), 1):
        reg = read(registry / "registration.json")
        assert len(reg["cases"]) == len(reg["published_plain"]) == 12
        for local, (g, p) in enumerate(
            zip(reg["cases"], reg["published_plain"], strict=True), 1
        ):
            rank = 12 * (block - 1) + local
            yield block, rank, "gather", g, 1.0
            yield block, rank, "plain", p, g["truth"]


def collect(a):
    previous = read(a.training / "source_private.json")
    donors = [r for r in previous["rows"] if r["group"] == "training"]
    split = a.snapshot / "garmentcodedata_datasplit.json"
    assert previous["split"] == digest(split)
    paths = defaultdict(list)
    for group, names in read(split).items():
        for name in names:
            paths[Path(name).name].append((group, name))
    held = []
    excluded = {r["sid"] for r in previous["rows"]}
    for _, rank, h, case, _ in roster(a):
        path = case["gid"].replace("__", "/")
        sid = Path(path).name
        if sid in excluded or paths[sid] != [("test", path)]:
            raise ValueError("Overlapping or unresolved official test sample")
        excluded.add(sid)
        held.append(
            {
                "group": "test",
                "history": h,
                "rank": rank,
                "sid": sid,
                "reason": "unique",
            }
        )
    with duckdb.connect(config={"threads": 1}) as con:
        con.execute("CREATE TEMP TABLE wanted(idx VARCHAR PRIMARY KEY)")
        con.executemany("INSERT INTO wanted VALUES (?)", [(r["sid"],) for r in held])
        query = "SELECT idx, descriptive_text, keywords FROM read_parquet(?) JOIN wanted USING(idx)"
        descriptions = con.execute(
            query, [str(a.snapshot / "gcd-mm.parquet")]
        ).fetchall()
    by_id = {sid: (d, kw) for sid, d, kw in descriptions}
    if len(descriptions) != len(by_id) or set(by_id) != {r["sid"] for r in held}:
        raise ValueError("Non-unique official test description")
    for r in held:
        d, kw = by_id[r["sid"]]
        if not d or not kw:
            raise ValueError("Missing official test description")
        r.update(description=d, keywords=". ".join(kw))
    record_json(
        a.out / "source_private.json",
        {"photo": previous["photo"], "split": previous["split"], "rows": donors + held},
    )


def grade(a):
    with (a.out / "decisions.csv").open() as f:
        decisions = {
            (int(r["rank"]), r["history"]): r
            for r in csv.DictReader(f)
            if r["group"] == "test"
        }
    rows = []
    for block, n, h, case, substitute in roster(a):
        if n > a.ranks:
            continue
        folder = a.dataset.joinpath(*case["gid"].split("__"))
        sid = folder.name
        src = folder / (sid + "_specification.json")
        if (
            digest(src) != case["spec"]
            or digest(folder / (sid + "_design_params.yaml")) != case["design"]
        ):
            raise ValueError("Altered test source")
        arm = (
            10
            * load_yaml(folder / (sid + "_body_measurements.yaml"))["body"][
                "arm_length"
            ]
        )
        ref = load_garmentcode(read(src))
        target = (
            load_garmentcode(
                native_spec(case["gid"], folder, min(1.2, case["truth"] + 0.05))
            )
            if h == "gather"
            else ref
        )
        r = decisions[n, h]
        with TemporaryDirectory(dir=a.out) as td:
            tmp = Path(td)
            swapped = tmp / "swapped.json"
            swapped.write_text(json.dumps(native_spec(case["gid"], folder, substitute)))
            for cond, path in (("intact", src), ("substituted", swapped)):
                actions = {
                    v["method"]: v
                    for v in execute(
                        path, src, arm, ref, target, tmp, h == "gather", True, False
                    )
                }

                choices = {True: actions["photo"], False: actions["permuted_photo"]}

                methods = {
                    m: choices[float(r[m]) > 0]
                    for m in (
                        "description",
                        "keywords",
                        "description_shuffle",
                        "keywords_shuffle",
                    )
                }
                cue = int(r["cue"])
                methods.update(
                    cue=choices[bool(cue)],
                    cue_ruler=choices[True] if cue else actions["received_ruler"],
                )
                for c in ("bit_received_ratio", "received_ruler", "archived_class"):
                    methods[c] = actions[c]
                for name, x in methods.items():
                    rows.append(
                        dict(
                            block=block,
                            rank=n,
                            history=h,
                            condition=cond,
                            **(x | {"method": name}),
                        )
                    )
    assert len(rows) == 36 * a.ranks
    save(a.out / f"cad{a.ranks}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("classify", "grade"))
    for k in ("dataset", "snapshot", "photo", "training", "first", "second", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--ranks", choices=(1, 24), default=24, type=int)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "first": digest(a.first / "registration.json"),
            "second": digest(a.second / "registration.json"),
            "training": digest(a.training / "source_private.json"),
            "script": digest(Path(__file__)),
            "classifier": digest(
                Path(__file__).with_name("test_published_sleeve_captions.py")
            ),
        },
    )
    if a.stage == "classify":
        if not (a.out / "source_private.json").exists():
            collect(a)
        classify(a)
    else:
        grade(a)
