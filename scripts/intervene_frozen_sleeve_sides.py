"""Replace left and right sleeve assemblies independently at fixed camera and target."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from grade_frozen_sleeve_profiles import case, predictor
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from sewable.gen.schema import _emit
from transfer_sleeve_witnesses import cap_edges
from infer_shared_construction_factors import oriented_lengths


def side(name):
    for s in ("right", "left"):
        if name.startswith(s + "_sleeve_") or name.startswith("sl_" + s + "_cuff_"):
            return s
    return None


def hybrid(clean, receipt, switched):
    if clean["meta"] != receipt["meta"]:
        raise ValueError("Changed metadata")
    out = deepcopy(clean)
    for i, (left, right) in enumerate(
        zip(clean["panels"], receipt["panels"], strict=True)
    ):
        name = left["name"]
        if name != right["name"] or (left != right and side(name) is None):
            raise ValueError("Different topology or change outside the sleeve assembly")
        if side(name) in switched:
            out["panels"][i] = right
    for row, alt in zip(out["stitches"], receipt["stitches"], strict=True):
        if row[:3] != alt[:3]:
            raise ValueError("Sewing addresses or orientation changed")
        for idx, address in enumerate(row[:2], 3):
            source = side(address[0])
            if row[idx] != alt[idx] and source is None:
                if (
                    address[0] not in ("left_ftorso", "right_ftorso")
                    or abs(row[idx] - alt[idx]) > 0.100001
                ):
                    raise ValueError("Unexpected change outside the sleeve assembly")
                source = address[0].split("_", 1)[0]
            if source in switched:
                row[idx] = alt[idx]
    return _emit(out)


def prepare(a):
    proto = read(a.base / "protocol.json")
    src = a.base / "queries.jsonl"
    if len(proto["cases"]) != 8 or proto["records"] != digest(src):
        raise ValueError("Wrong registered inputs")
    q = {r["id"]: r for r in map(json.loads, src.read_text().splitlines())}
    cases = deepcopy(proto["cases"])
    rows = []
    for key, rec in cases.items():
        row = q[key + "_redraft"]
        ref = q[key + "_received"]
        if row["images"] != ref["images"] or row["messages"][-1] != ref["messages"][-1]:
            raise ValueError("Different image or target")
        orig = row["geometry_text"]
        incoming = ref["geometry_text"]
        a0, b0 = map(json.loads, (orig, incoming))
        if (
            hybrid(a0, b0, set()) != orig
            or hybrid(a0, b0, {"left", "right"}) != incoming
        ):
            raise ValueError(
                "Composing both sides does not reproduce the exact model input"
            )
        for s in ("right", "left"):
            label = s + "_only"
            geom = hybrid(a0, b0, {s})
            if geom in (orig, incoming):
                raise ValueError("Empty side intervention")
            copy = deepcopy(row)
            rid = key + "_" + label
            copy.update(id=rid, garment_id=rid, geometry_text=geom)
            msg = copy["messages"][1]["content"][1]
            if msg["text"].count(orig) != 1:
                raise ValueError("Ambiguous geometry slot")
            msg["text"] = msg["text"].replace(orig, geom)
            obj = json.loads(geom)
            edges = cap_edges(obj)
            lengths = oriented_lengths(obj)
            rec["roles"][label] = {}
            for h in ("f", "b"):
                sl, to = edges["right", h]
                rec["roles"][label][h] = dict(
                    sleeve=sl, torso=to, torso_mm=lengths[sl, to][1]
                )
            rows.append(copy)
    a.out.mkdir(parents=True, exist_ok=True)
    f = a.out / "queries.jsonl"
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if f.exists():
        if f.read_text() != data:
            raise ValueError("Existing intervention records differ")
    else:
        f.write_text(data)
    record_json(
        a.out / "protocol.json",
        dict(
            frozen=proto["frozen"],
            base=digest(a.base / "protocol.json"),
            records=digest(f),
            cases=cases,
            n=len(rows),
        ),
    )


def grade(a):
    proto = read(a.out / "protocol.json")
    f = a.out / "queries.jsonl"
    if proto["base"] != digest(a.base / "protocol.json") or proto["records"] != digest(
        f
    ):
        raise ValueError("Changed experiment")
    a.source = "model"
    a.cohort = "eight"
    a.prefix_batches = None
    q = {r["id"]: r for r in map(json.loads, f.read_text().splitlines())}
    pred = predictor(a, proto)
    if list(q) != list(pred):
        raise ValueError("Incomplete interventions")
    result = []
    for key, rec in proto["cases"].items():
        with TemporaryDirectory(dir=a.out) as tmp:
            result.extend(
                case(a, rec, key, q, pred, Path(tmp), views=("right_only", "left_only"))
            )
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, result[0])
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase", required=True)
    for mode in ("prepare", "grade"):
        cmd = sub.add_parser(mode)
        for k in (
            ("base", "out")
            if mode == "prepare"
            else ("base", "out", "root", "dataset", "reports", "baseline", "output")
        ):
            cmd.add_argument(k, type=Path)
    a = p.parse_args()
    (prepare if a.phase == "prepare" else grade)(a)
