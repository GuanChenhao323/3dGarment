"""Query the pinned generator on the actual source-relative four-sleeve substitution."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from adaptive_sleeve_handoff import arcs, width
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from grade_frozen_sleeve_profiles import decode, predictor
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_published_sleeves_frozen_v2 import interpreted_messages, roster
from test_shared_sleeve_reach_families import save
from test_source_relative_sleeve_substitution import case, relative
from transfer_sleeve_witnesses import cap_edges

from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import geometry_text


def prepare(a, parent, templates):
    questions = []
    mapping = {}
    all_cases = {}
    received = {
        (x["rank"], x["history"]): (key, x)
        for key, x in parent["cases"].items()
        if x["condition"] == "substituted"
    }
    for n, h, c, _ in roster(a):
        key, record = received[n, h]
        d = a.dataset.joinpath(*c["gid"].split("__"))
        source = d / (d.name + "_specification.json")
        old = Path(record["receipt"])
        if (
            digest(source) != c["spec"]
            or digest(old) != record["paper_digest"]
            or digest(d / (d.name + "_design_params.yaml")) != c["design"]
        ):
            raise ValueError("Changed source or frozen incoming geometry")
        doc = relative(read(source), native_spec(c["gid"], d, None), read(old))
        info = {"rank": n, "history": h, "key": key, "available": bool(doc is not None)}
        all_cases[key] = info
        if doc is None:
            continue
        paper = a.out / (key + ".json")
        doc = registered_spec(paper, doc, create=True)
        row = templates[key]
        img = Path(row["images"][0])
        if digest(img) != record["photo"]:
            raise ValueError("Changed source photo")
        text = geometry_text(
            load_garmentcode(doc), stitch_lengths=True, include_placement=True
        )
        msg = row["messages"][1]["content"]
        if (
            msg[0]["image"] != str(img)
            or msg[1]["text"].count(row["geometry_text"]) != 1
        ):
            raise ValueError("Unverified model input")
        row["messages"][1]["content"][1]["text"] = msg[1]["text"].replace(
            row["geometry_text"], text
        )
        row["geometry_text"] = text
        obj = json.loads(text)
        cap = cap_edges(obj)
        lengths = oriented_lengths(obj)
        roles = {}
        for half in ("f", "b"):
            s, t = cap["right", half]
            roles[half] = {"sleeve": s, "torso": t, "torso_mm": lengths[s, t][1]}
        mapping[key] = dict(
            **info, roles=roles, receipt=str(paper), paper_digest=digest(paper)
        )
        questions.append(row)
    if len(all_cases) != len(received):
        raise ValueError("Incomplete local roster")
    out = a.out / "queries.jsonl"
    with TemporaryDirectory(dir=a.out) as tmp:
        q = Path(tmp) / "queries.jsonl"
        q.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in questions)
        )
        if out.exists() and digest(q) != digest(out):
            raise ValueError("Changed local prompts")
        q.replace(out)
    record_json(
        a.out / "protocol.json",
        {
            "source": parent["source"],
            "parent": digest(a.frozen / "protocol.json"),
            "cases": mapping,
            "eligibility": all_cases,
            "records": digest(out),
            "frozen": parent["frozen"],
            "n": len(questions),
            "script": digest(Path(__file__)),
        },
    )


def grade(a, parent):
    local = read(a.out / "protocol.json")
    if local["parent"] != digest(a.frozen / "protocol.json") or local[
        "records"
    ] != digest(a.out / "queries.jsonl"):
        raise ValueError("Changed local registration")
    pred = predictor(a, local)
    with (a.frozen / "ease_scores.csv").open() as f:
        archived = {
            (int(r["rank"]), r["history"]): r
            for r in csv.DictReader(f)
            if r["method"] == "model_upper" and r["condition"] == "intact"
        }
    rows = []
    for key, x in local["eligibility"].items():
        n, h = x["rank"], x["history"]
        c = read(a.study / "registration.json")[
            ("cases" if h == "gather" else "published_plain")
        ][n - 1]
        pack = {"paper": None, "selected": None, "symbol": None}
        if x["available"]:
            r = local["cases"][key]
            paper = Path(r["receipt"])
            if digest(paper) != r["paper_digest"]:
                raise ValueError("Local input changed")
            raw = load_garmentcode(read(paper))
            bits = width(arcs(raw))
            roles = r["roles"]
            names, interval = decode(
                pred[key], roles, [roles[k]["torso_mm"] for k in ("f", "b")], 1.2
            )
            # The first policy uses the model relations only. The class input applies to the other controls.
            name, flag, symbol = interpreted_messages(
                names, interval, raw, False, bits
            )[0]
            if name != "model_upper":
                raise ValueError("Changed policy ordering")
            pack = {"paper": paper, "selected": flag, "symbol": symbol}
        rows.extend(
            case(
                a, n, h, c, parent["cases"][key], archived[n, h], model_at_receipt=pack
            )
        )
    with TemporaryDirectory(dir=a.out) as tmp:
        q = Path(tmp) / "all.csv"
        save(q, rows)
        q.replace(a.out / "all.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "grade"))
    for k in ("dataset", "study", "baseline", "frozen", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.prefix_batches = None
    a.out.mkdir(parents=True, exist_ok=True)
    parent = read(a.frozen / "protocol.json")
    if parent["source"] != digest(a.study / "registration.json") or parent[
        "records"
    ] != digest(a.frozen / "queries.jsonl"):
        raise ValueError("Changed original experiment")
    if a.stage == "prepare":
        with (a.frozen / "queries.jsonl").open() as f:
            templates = {r["id"]: r for r in map(json.loads, f)}
        prepare(a, parent, templates)
    else:
        grade(a, parent)
