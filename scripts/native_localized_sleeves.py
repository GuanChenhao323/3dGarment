"""Register and export blind sleeve repairs by observed movement and program stratum."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from evaluate_contextual_seam_lengths import selected_rows
from export_repair_spec import native_edges
from learn_paired_panel_repairs import load
from localize_sleeve_damage import digest
from native_stitch_indices import load_indexed_native
from prepare_recovered_drapes import record_json
from probe_collapsed_seams import native_mesh
from repair_localized_sleeves import evaluate_case
from transfer_sleeve_witnesses import held_out_models

ARMS = (
    "native",
    "pristine",
    "raw",
    "original",
    "other_three",
    "mixture",
    "all_four",
    "known_damage",
)


def register(a):
    exclude = set(json.loads(a.exclude.read_text())["ids"])
    groups = {}
    for f in a.repairs.glob("*_broad.json"):
        r = json.loads(f.read_text())
        if r["id"] in exclude:
            continue
        key = (r["asymmetry"], r["arms"]["mixture"]["max_move_mm"] > 0.1)
        groups.setdefault(key, []).append(r["id"])
    if sum(map(len, groups.values())) != 46:
        raise ValueError(
            "Expected the 50-design matched cohort minus the original native four"
        )
    ids = []
    strata = []
    for asymmetric in (True, False):
        for moved in (True, False):
            pool = groups.get((asymmetric, moved), [])
            ordered = sorted(
                pool,
                key=lambda s: hashlib.sha256(
                    ("blind-cap-native-v1:" + s).encode()
                ).digest(),
            )
            chosen = ordered[: 2 if moved else 1]
            ids.extend(chosen)
            strata.append(
                dict(
                    asymmetric=asymmetric, moved=moved, available=len(pool), ids=chosen
                )
            )
    record_json(
        a.out,
        {
            "ids": ids,
            "arms": list(ARMS),
            "strata": strata,
            "repair_protocol": digest(a.repairs / "protocol.json"),
            "exclude": digest(a.exclude),
            "selection": "broad model movement over 0.1 mm, two moved and one stationary per program stratum by hash",
            "endpoint": "eight normalized chord-vector errors relative to the pristine simulation, one per material edge, with native failures and whole-surface errors retained",
        },
    )


def export(a):
    roster = json.loads(a.roster.read_text())
    if roster["repair_protocol"] != digest(a.repairs / "protocol.json") or roster[
        "arms"
    ] != list(ARMS):
        raise ValueError("Different repair cohort or arms")
    ids = set(roster["ids"])
    predictions = json.loads((a.detection / "results.json").read_text())
    info = json.loads((a.repairs / "protocol.json").read_text())
    if info["detector"] != predictions["registration"] or info["weights"] != digest(
        a.weights
    ):
        raise ValueError("Different CAD detector or solver")
    clean = selected_rows(a.clean, None, ids)
    broad = selected_rows(a.broad, None, ids)
    fit = json.loads(a.fit.read_text())
    weights, _ = load(a.weights)
    net = held_out_models(
        a.archive, a.training_clean, {r["design_id"] for r in clean.values()}
    )["paired"]
    rowmap = {
        r["id"]: r
        for r in predictions["rows"]
        if r["view"] == "broad" and r["cohort"] == "test"
    }
    res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    a.out.mkdir(parents=True, exist_ok=True)
    allrows = {}
    for rid in roster["ids"][: a.limit]:
        gid = rid.removesuffix(":geo2con")
        batch, body, sid = gid.split("__")
        fname = sid + "_specification.json"
        original = a.dataset / batch / body / sid / fname
        native = json.loads(original.read_text())
        _, index = load_indexed_native(native)
        case = a.out / sid
        case.mkdir(exist_ok=True)
        edges = rowmap[rid]["edges"]
        indices = []
        for ends in edges:
            group = {tuple(e) for e in ends}
            hits = [i for i, s in index.items() if {s.a, s.b} == group]
            if len(hits) != 1:
                raise ValueError("Ambiguous native gather")
            indices.append(hits[0])

        def save(name, pat):
            if name not in ARMS:
                return
            obj, _ = native_edges(native, pat)
            folder = case / name
            folder.mkdir(exist_ok=True)
            record_json(folder / fname, obj)

        rec = evaluate_case(
            broad[rid],
            clean[rid],
            rowmap[rid],
            predictions["thresholds"],
            net,
            weights,
            fit,
            export=save,
        )
        if rec != json.loads((a.repairs / (sid + "_broad.json")).read_text()):
            raise ValueError("Blind CAD replay differs from completed study")
        cache = {}
        rows = {}
        for arm in ARMS:
            path = original if arm == "native" else case / arm / fname
            sig = digest(path)
            _, idx = load_indexed_native(path)
            if index.keys() != idx.keys() or any(
                (s.a, s.b) != (idx[i].a, idx[i].b) for i, s in index.items()
            ):
                raise ValueError("Native stitch identities changed")
            if sig not in cache:
                cache[sig] = native_mesh(path, res)
            rows[arm] = {
                "sha256": sig,
                "native_stitch_indices": indices,
                "target": [e for ends in edges for e in ends],
                "mesh": cache[sig],
                "id": gid,
                "arm": arm,
            }
            if arm != "native":
                record_json(case / arm / "export.json", rows[arm])
        record_json(case / "preflight.json", rows)
        allrows[gid] = rows
    if len(allrows) == len(ids):
        record_json(a.out / "preflight.json", allrows)
        lines = "".join(g + "\n" for g in allrows)
        idsfile = a.out / "ids.txt"
        if idsfile.exists() and idsfile.read_text() != lines:
            raise ValueError("Native roster changed")
        if not idsfile.exists():
            idsfile.write_text(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("register")
    for key in ("repairs", "exclude", "out"):
        r.add_argument("--" + key, type=Path, required=True)
    e = sub.add_parser("export")
    for key in (
        "roster",
        "repairs",
        "detection",
        "fit",
        "weights",
        "archive",
        "training-clean",
        "clean",
        "broad",
        "config",
        "dataset",
        "out",
    ):
        e.add_argument("--" + key, type=Path, required=True)
    e.add_argument("--limit", type=int)
    a = p.parse_args()
    (register if a.action == "register" else export)(a)
