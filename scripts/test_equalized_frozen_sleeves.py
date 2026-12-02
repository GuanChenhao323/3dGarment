"""Remove intended gathers from both received sleeves at fixed target photograph."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from grade_frozen_sleeve_profiles import case, predictor
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import geometry_text
from transfer_sleeve_witnesses import cap_edges


def prepare(a):
    base = read(a.base / "protocol.json")
    src = a.base / "queries.jsonl"
    if len(base["cases"]) != 43 or digest(src) != base["records"]:
        raise ValueError("Unexpected registered 43-design cohort")
    q = {r["id"]: r for r in map(json.loads, src.read_text().splitlines())}
    cases = deepcopy(base["cases"])
    result = []
    for key, rec in cases.items():
        row = deepcopy(q[key + "_redraft"])
        orig = row["geometry_text"]
        folder = a.dataset.joinpath(*rec["gid"].split("__"))
        if digest(Path(row["images"][0])) != rec["photo"]:
            raise ValueError("Changed target photograph")
        spec = native_spec(rec["gid"], folder, 1.0)
        geom = geometry_text(
            load_garmentcode(spec), stitch_lengths=True, include_placement=True
        )
        msg = row["messages"][1]["content"][1]
        if msg["text"].count(orig) != 1:
            raise ValueError("Ambiguous geometry span")
        msg["text"] = msg["text"].replace(orig, geom)
        rid = key + "_equalized"
        row.update(id=rid, garment_id=rid, geometry_text=geom)
        obj = json.loads(geom)
        edges = cap_edges(obj)
        lengths = oriented_lengths(obj)
        rec["roles"]["equalized"] = {}
        for h in ("f", "b"):
            sl, to = edges["right", h]
            rec["roles"]["equalized"][h] = dict(
                sleeve=sl, torso=to, torso_mm=lengths[sl, to][1]
            )
        result.append(row)
    a.out.mkdir(exist_ok=True, parents=True)
    path = a.out / "queries.jsonl"
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result)
    if path.exists():
        if path.read_text() != data:
            raise ValueError("Query set changed")
    else:
        path.write_text(data)
    record_json(
        a.out / "protocol.json",
        dict(
            base=digest(a.base / "protocol.json"),
            frozen=base["frozen"],
            cases=cases,
            n=len(result),
            records=digest(path),
        ),
    )


def grade(a):
    proto = read(a.out / "protocol.json")
    path = a.out / "queries.jsonl"
    if proto["base"] != digest(a.base / "protocol.json") or proto["records"] != digest(
        path
    ):
        raise ValueError("Different equalized cohort")
    a.source = "model"
    a.cohort = "natural"
    a.prefix_batches = None
    queries = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
    pred = predictor(a, proto)
    if list(pred) != list(queries):
        raise ValueError("Incomplete equalized model outputs")
    rows = []
    for key, rec in proto["cases"].items():
        with TemporaryDirectory(dir=a.out) as tmp:
            rows.extend(
                case(a, rec, key, queries, pred, Path(tmp), views=("equalized",))
            )
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase", required=True)
    for stage in ("prepare", "grade"):
        q = sub.add_parser(stage)
        keys = (
            ("base", "dataset", "out")
            if stage == "prepare"
            else ("base", "dataset", "out", "root", "reports", "baseline", "output")
        )
        for k in keys:
            q.add_argument(k, type=Path)
    a = p.parse_args()
    (prepare if a.phase == "prepare" else grade)(a)
