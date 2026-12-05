"""Transfer a native edit displacement to the actual released sleeve before testing a frozen source packet."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from adaptive_sleeve_handoff import arcs, width
from audit_published_sleeve_substitutions import grade, sleeve_geometry
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from execute_published_sleeve_photo_decisions import encoded
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from semantic_sleeve_edit import emphasize
from sleeve_source_seam_measurements import calibrated_class
from test_external_sleeve_length_handoffs import NAMES
from test_paired_release_grading import transfer
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def valid_stitch_addresses(doc):
    pat = doc["pattern"]
    panels = pat["panels"]
    return all(
        side["panel"] in panels
        and 0 <= int(side["edge"]) < len(panels[side["panel"]]["edges"])
        for stitch in pat["stitches"] for side in stitch[:2]
    )


def relative(source, base, alt):
    if not valid_stitch_addresses(source):
        return None
    if sleeve_geometry(source, base) is None or sleeve_geometry(source, alt) is None:
        return None
    result = transfer(alt, base, source)
    return sleeve_geometry(source, result) if result is not None else None


def case(a, n, h, c, registered, model, *, model_at_receipt=None):
    f = a.dataset.joinpath(*c["gid"].split("__"))
    src = f / (f.name + "_specification.json")
    path = Path(registered["receipt"])
    if (
        digest(src) != c["spec"]
        or digest(path) != registered["paper_digest"]
        or digest(f / (f.name + "_design_params.yaml")) != c["design"]
    ):
        raise ValueError("Changed patterns or program")
    source = read(src)
    base = native_spec(c["gid"], f, None)
    incoming = relative(source, base, read(path))
    neutral = relative(source, base, base)
    target = (
        relative(source, base, native_spec(c["gid"], f, min(1.2, c["truth"] + 0.05)))
        if h == "gather"
        else source
    )
    if neutral is None and incoming is not None:
        raise ValueError("Missing null control for a supported input")
    if neutral is not None:
        x, y = (load_garmentcode(s) for s in (source, neutral))
        error = max(
            float(np.linalg.norm(e.point(t) - g.point(t)))
            for k in NAMES
            for e, g in zip(x.panels[k].edges, y.panels[k].edges, strict=True)
            for t in (0, 0.25, 0.5, 0.75, 1)
        )
        if error > 1e-5:
            raise ValueError("No-op displaces the released sleeve")
    rows = []
    grade(rows, n, h, "null", "input", neutral, source)
    grade(rows, n, h, "substitution", "input", incoming, source)
    arm = 10 * load_yaml(f / (f.name + "_body_measurements.yaml"))["body"]["arm_length"]
    with TemporaryDirectory(dir=a.out) as td:
        root = Path(td)
        sent = root / "received.json"
        received_bits = (
            width(arcs(load_garmentcode(incoming))) if incoming is not None else None
        )
        if incoming is not None:
            sent.write_text(json.dumps(incoming))
        methods = ["source_model", "source_ruler", "received_ruler"]
        if model_at_receipt is not None:
            if (incoming is None) != (model_at_receipt["paper"] is None):
                raise ValueError("Changed local substitution eligibility")
            if incoming is not None:
                incoming = registered_spec(model_at_receipt["paper"], incoming)
                sent.write_text(json.dumps(incoming))
            methods.append("received_model")
        for name in methods:
            flag = symbol = None
            if name == "source_model":
                flag = None if model["selected"] == "" else model["selected"] == "1"
                symbol = model["emitted_symbol"]
            elif name == "received_model":
                flag, symbol = model_at_receipt["selected"], model_at_receipt["symbol"]
            elif name == "source_ruler" or incoming is not None:
                paper = src if name == "source_ruler" else sent
                flag = calibrated_class(load_garmentcode(read(paper)), 0.1)
                symbol = encoded(paper, flag)
            cut = edit = None
            if symbol and len(symbol) == received_bits and flag is not None:
                cp, ep = root / (name + "_repair.json"), root / (name + "_edit.json")
                repair(sent, symbol, arm, cp, consistent=False)
                emphasize(cp, arm, ep, flag)
                cut, edit = read(cp), read(ep)
            for stage, doc, ref in (("repair", cut, source), ("edit", edit, target)):
                grade(rows, n, h, name, stage, doc, ref)
                rows[-1].update(
                    selected=None if flag is None else int(flag),
                    bits=len(symbol) if symbol else None,
                )
    return rows


def run(a):
    proto = read(a.frozen / "protocol.json")
    if proto["source"] != digest(a.study / "registration.json"):
        raise ValueError("Changed roster")
    cases = {
        (r["rank"], r["history"]): r
        for r in proto["cases"].values()
        if r["condition"] == "substituted"
    }
    score = a.frozen / "ease_scores.csv"
    with score.open() as f:
        packets = {
            (int(r["rank"]), r["history"]): r
            for r in csv.DictReader(f)
            if r["method"] == "model_upper" and r["condition"] == "intact"
        }
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "roster": proto["source"],
            "cases": digest(a.frozen / "protocol.json"),
            "packets": digest(score),
            "script": digest(Path(__file__)),
        },
    )
    all_rows = []
    for n, h, c, _ in roster(a):
        dest = a.out / f"{n:02}_{h}.csv"
        if not dest.exists():
            rows = case(a, n, h, c, cases[n, h], packets[n, h])
            with TemporaryDirectory(dir=a.out) as td:
                p = Path(td) / "scores.csv"
                save(p, rows)
                p.replace(dest)
        with dest.open() as f:
            all_rows.extend(csv.DictReader(f))
    if not (a.out / "all.csv").exists():
        save(a.out / "all.csv", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "frozen", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
