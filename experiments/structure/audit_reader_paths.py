"""Read sealed 8B outcome pairs without changing training, inference or primary tests."""

import argparse
import csv
import math
from pathlib import Path

import audit_harvest_eligibility as harvest
import grade_stitch_addresses as controls
import paired_endpoint as endpoint
from check_plan_evidence import render
from predict_stitch_program import digest, read, record_json

from experiments.structure import reader_paths as paths

VALID = "dd93ce05d4bb731802c860f1f2d99e24201ead1b08198b071bb43750bfd6a57a"
TEST = "61e005e3c76b37dedf7ab5ee2b60458eb2f29bf9b3f3864397ec11829f00440f"


def require(condition):
    if not condition:
        raise ValueError("Incomplete or inconsistent paired archive")


def seal(folder, n, width, extra=()):
    meta = read(folder / "all/done.json")
    require(meta["source"] == digest(folder / "protocol.json"))
    expected = {f"case_{i:0{width}d}.json" for i in range(1, n + 1)} | set(extra)
    require(set(meta["files"]) == expected)
    for name in sorted(expected):
        require(meta["files"][name] == digest(folder / name))
    return meta["source"]


def gate(root, receipt):
    # Check completion artifacts before opening any test outcome or prediction.
    required = (
        "plan.json",
        "inputs.json",
        "decoded.json",
        "graded.json",
        "primary.json",
        "grade/scores.csv",
        "grade/summary.json",
        "grade/protocol.json",
        "controls_blind/all/done.json",
        "controls_grade/all/done.json",
        "harvest_sensitivity.json",
    )
    require(all((root / k).is_file() for k in required))
    require(digest(root / "plan.json") == TEST)
    final = endpoint.locked(root / "harvest_sensitivity.json", receipt)
    require(
        final["primary"] == digest(root / "primary.json")
        and final["controls"] == digest(root / "controls_grade/all/done.json")
        and final["code"] == digest(Path(harvest.__file__))
        and len(final["by_rank"]) == endpoint.N
        and bool(final["shards"])
    )
    return final


def primary(root, plan, protocol, n):
    grade = root / "grade"
    locked = read(root / "graded.json")
    require(
        locked["n"] == n
        and locked["scores"] == digest(grade / "scores.csv")
        and locked["protocol"] == digest(grade / "protocol.json")
    )
    cases = endpoint.locked(root / "inputs.json", plan["inputs"])
    endpoint.cohort(cases, "val" if n == 500 else "test", n)
    proof, seals = endpoint.predictions(root, cases, plan, protocol)
    require(proof == protocol and seals == locked["batches"])
    with (grade / "scores.csv").open(newline="") as f:
        raw = list(csv.DictReader(f))
    by = {(int(r["rank"]), r["arm"], r["method"]): r for r in raw}
    require(len(raw) == len(by) == 7 * n)
    rows = [
        {
            k: v
            if k in ("arm", "method", "status")
            else None
            if not v
            else float(v)
            if k in ("iou", "f1", "cd_mm", "max_l1_mm")
            else int(v)
            for k, v in r.items()
        }
        for r in raw
    ]
    totals, result = endpoint.paired(rows, n)
    require(totals == read(grade / "summary.json"))
    return by, endpoint.assemble(rows, n), result


def load(root, lookup, receipt):
    reserved = receipt is not None
    n = endpoint.N if reserved else 500
    if reserved:
        final = gate(root, receipt)
        plan = read(root / "plan.json")
        require(
            plan["n"] == n
            and plan["reservation"] == endpoint.RESERVATION
            and plan["development"] == endpoint.DEVELOPMENT
            and plan["driver"] == digest(Path(endpoint.__file__))
            and plan["controls"]["fit"] == endpoint.controls.FIT
        )
        reserve = endpoint.locked(
            root.parent / "holdout/reservation.json", endpoint.RESERVATION
        )
        require(final["splits"] == reserve["split_sha256"])
        lookup = root / "controls_grade"
        blind = root / "controls_blind"
        seal(blind, n, 4)
    else:
        require(lookup is not None and root.name != "reserved_e1")
        plan = endpoint.locked(root / "plan.json", endpoint.PLAN)
        require(
            digest(root / "graded.json") == endpoint.DEVELOPMENT
            and digest(lookup / "all/done.json") == VALID
        )
    protocol = read(root / "grade/protocol.json")
    meta = read(lookup / "protocol.json")
    width = 4 if reserved else 3
    source = seal(lookup, n, width, ("all/scores.csv", "all/pairs.csv"))
    if reserved:
        require(
            read(root / "decoded.json")
            == {"protocol": protocol, "batches": read(root / "graded.json")["batches"]}
        )
        require(
            protocol["reference"]
            == reserve["sources"]["sft/freeze_v2_len/sft.test.jsonl"]
        )
        require(
            read(blind / "protocol.json")
            == {
                **plan["controls"],
                "inputs": plan["inputs"],
                "texts": protocol["texts"],
            }
        )
        require(
            meta
            == {
                "projection": digest(blind / "all/done.json"),
                "scores": digest(root / "graded.json"),
                "code": digest(Path(endpoint.controls.__file__)),
            }
        )
    else:
        require(meta["refs"] == protocol["reference"])
    raw, designs, result = primary(root, plan, protocol, n)
    if reserved:
        require(read(root / "primary.json") == result)
    records = []
    pairs = []
    for i, d in enumerate(designs, 1):
        v = read(lookup / f"case_{i:0{width}d}.json")
        require(v["rank"] == i)
        if reserved:
            require(read(blind / f"case_{i:04d}.json")["rank"] == i)
        else:
            require(v["source"] == source)
        methods = v["results"]
        require(set(methods) == set(paths.POLICIES))
        for k, r in methods.items():
            arm, method = k.split("_")
            paths.validate(r, d[arm + "_raw"])
            if method in ("equal", "emitted"):
                controls.replay(
                    r, raw[i, arm, "equal" if method == "equal" else "predicted"]
                )
        records.append(methods)
        pairs.append(
            {
                **methods,
                "geometry_raw": d["geometry_raw"],
                "program_raw": d["program_raw"],
            }
        )
    for name, rows in controls.tables(records).items():
        require(render(rows) == (lookup / "all" / name).read_bytes())
    if reserved:
        checks = harvest.compare(
            dict(enumerate(final["by_rank"], 1)), raw, lambda i: records[i - 1]
        )
        require(final["table"] == harvest.table(list(checks)))
    return pairs, result


def crosscheck(rows, exact):
    (row,) = [r for r in rows if r["path"] == "total" and r["metric"] == "t2"]
    a, b = row["higher"], row["lower"]
    p = min(
        1, 2 * sum(math.comb(a + b, k) for k in range(min(a, b) + 1)) / 2 ** (a + b)
    )
    require(
        row["n"] == exact["n"]
        and a == exact["n10"]
        and b == exact["n01"]
        and math.isclose(p, exact["p_exact"], rel_tol=1e-10, abs_tol=1e-300)
    )
    return p


def main(root, out, validation_controls, release, published):
    pairs, primary_result = load(root, validation_controls, release)
    scores = paths.summarize(pairs)
    p = crosscheck(scores, primary_result["exact"])
    cohort = "reserved" if release else "development"
    name = cohort + "_reader_paths.csv"
    require(
        out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        and not any(
            out.resolve().is_relative_to(v.resolve())
            for v in (root, validation_controls)
            if v
        )
    )
    d = out / "all"
    data = render(scores)
    if not published:
        d.mkdir(parents=True, exist_ok=True)
        if not (d / name).exists():
            (d / name).write_bytes(data)
    require((d / name).read_bytes() == data)
    info = {
        "file": digest(d / name),
        "graded": digest(root / "graded.json"),
        "release": release or VALID,
        "n": len(pairs),
        "code": [
            digest(Path(f)) for f in (__file__, paths.__file__, "docs/reader-paths.md")
        ],
    }
    if published:
        require(
            read(d / "done.json") == info and Path("reports", name).read_bytes() == data
        )
    else:
        record_json(d / "done.json", info)
    print(cohort, len(scores), len(pairs), p, digest(d / "done.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--validation-controls", type=Path)
    source.add_argument(
        "--release", help="Digest of the final reserved harvest_sensitivity.json"
    )
    parser.add_argument("--published", action="store_true")
    main(**vars(parser.parse_args()))
