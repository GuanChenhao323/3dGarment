"""Test the receiver on two native products of the same declared drafting settings."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from audit_frozen_native_side_intents import SIDES
from certify_sleeve_cap_station import controls, upper
from edit_matched_cap_intents import read
from exchange_blind_sleeves import apply, pack, pack_controls, shared
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_preserve_intact_sleeve import side_bytes
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative


def assess(a, rank, item, root):
    act = prepare_actions(a.data, item)
    native = act.draft(act.declared)
    after = act.draft(act.future(act.declared))
    cuts = {"release": act.source, "redraft": native}
    goals = {"release": relative(act.source, native, after), "redraft": after}
    sample = a.data.joinpath(*item["gid"].split("__"))
    config = sample / (sample.name + "_design_params.yaml")
    body = sample / (sample.name + "_body_measurements.yaml")
    template = root / "template.json"
    shared(SimpleNamespace(gid=item["gid"], design=config, out=template))
    files = {}
    wires = {}
    for name, doc in cuts.items():
        files[name] = root / (name + ".json")
        files[name].write_text(json.dumps(doc, allow_nan=False))
        for method, sender in (
            ("shape_offset", pack),
            ("sparse_controls", pack_controls),
        ):
            wire = root / (name + method + ".bin")
            sender(
                SimpleNamespace(
                    source=files[name],
                    design=config,
                    shared=template,
                    body=body,
                    out=wire,
                )
            )
            wires[name, method] = wire
    rows = []
    for src, authored in cuts.items():
        for receipt, incoming in cuts.items():
            for method in ("keep", "shape_offset", "sparse_controls"):
                if method == "keep":
                    repaired = incoming
                    edited = relative(incoming, native, after)
                    size, distinct = 0, 0
                else:
                    wire = wires[src, method]
                    result = root / (src + receipt + method)
                    try:
                        apply(
                            SimpleNamespace(
                                incoming=files[receipt],
                                packet=wire,
                                shared=template,
                                body=body,
                                out=result,
                            )
                        )
                        repaired, edited = (
                            read(result / "repair.json"),
                            read(result / "edit.json"),
                        )
                    except ValueError as exc:
                        if (
                            str(exc)
                            != "The received topology cannot support this repair and edit"
                        ):
                            raise
                        repaired = edited = None
                    size = wire.stat().st_size
                    distinct = int(
                        wires["release", method].read_bytes()
                        != wires["redraft", method].read_bytes()
                    )
                rp, ep = metric(repaired, authored), metric(edited, goals[src])
                pairs = (
                    [(controls(repaired, s), controls(authored, s)) for s in SIDES]
                    if repaired is not None
                    else []
                )
                intact = [
                    side_bytes(incoming, s) == side_bytes(authored, s) for s in SIDES
                ]
                rows.append(
                    {
                        "rank": rank,
                        "source": src,
                        "receipt": receipt,
                        "method": method,
                        "bytes": size,
                        "distinct_messages": distinct,
                        "repair_status": rp.get("status", "scored"),
                        "edit_status": ep.get("status", "scored"),
                        "repair": int(rp["full"]),
                        "edit": int(ep["full"]),
                        "joint": int(rp["full"] and ep["full"]),
                        "repair_mm": rp["sleeve_mm"],
                        "edit_mm": ep["sleeve_mm"],
                        "intact_sides": sum(intact),
                        "intact_preserved": sum(
                            ok
                            and repaired is not None
                            and side_bytes(repaired, s) == side_bytes(authored, s)
                            for s, ok in zip(SIDES, intact, strict=True)
                        ),
                        "repaired_endpoint_mm": max(
                            (
                                float(
                                    np.linalg.norm(
                                        x[[0, -1]] - y[[0, -1]], axis=1
                                    ).max()
                                )
                                for x, y in pairs
                            ),
                            default=None,
                        ),
                        "repaired_cap_upper_mm": max(
                            (upper(x, y) for x, y in pairs), default=None
                        ),
                    }
                )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    cohort = read(plan)
    if cohort.get("external_native") == "first-six-external-native-handoffs-v1":
        selection = a.cohort / "selection.json"
        original = read(selection)["method_files"][Path(__file__).name]
        if cohort["selection"] != digest(selection) or original not in (
            digest(Path(__file__)),
            "802684ed82f06ff669db13dbee79c816965b14e4c32d23ede02187b4d348c78c",
        ):
            raise ValueError("Changed prospective method or selection")
    elif cohort.get("positions") not in ([1345, 1728], [1729, 1878]):
        raise ValueError("Wrong native replay cohort")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "code": digest(Path(__file__)),
            "receiver": digest(Path(__file__).with_name("exchange_blind_sleeves.py")),
            "selection": "every bilateral garment; no filtering on source/redraft disagreement",
            "histories_and_receipts": [
                "published cut",
                "native redraft at exact declared settings",
            ],
            "control": "keep input; follow-up edit with oracle native parameter displacement",
            "frames": "measure both endpoint errors; do not assume common endpoints",
        },
    )
    rows = []
    for rank, item in enumerate(cohort["roster"], 1):
        if item["mask"] == "11":
            dest = a.out / f"r{rank:03}.csv"
            if not dest.exists():
                with TemporaryDirectory(dir=a.out) as tmp:
                    atomic_table(dest, assess(a, rank, item, Path(tmp)))
            rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
