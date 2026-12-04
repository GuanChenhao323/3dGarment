"""Compare equal-size source records whose flags come from a ruler, frozen model or CAD."""

import argparse
import json
from pathlib import Path

from audit_frozen_native_side_intents import SIDES, interpret, measure
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from resolve_mixed_gather_failures import encode_reading
from run_chunked_validation import verified_predictions
from summarize_sleeve_material_repair import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table
from test_unilateral_hidden_gather_amount import observed
from transfer_sleeve_witnesses import cap_edges


def run(a):
    cohort = read(a.study / "protocol.json")
    model = read(a.model / "protocol.json")
    path = a.model / "registered_records.jsonl"
    if model["cohort"] != digest(a.study / "protocol.json") or model[
        "records"
    ] != digest(path):
        raise ValueError("Incorrect model inputs")
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    raw = a.model / "predictions/raw.jsonl"
    preds = verified_predictions(raw, [r["id"] for r in rows])
    old = {
        (int(r["rank"]), r["arm"], r["method"]): r
        for r in table(a.study / "scores.csv")
    }
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        dict(
            inputs=digest(path),
            predictions=digest(raw),
            baseline=digest(a.study / "scores.csv"),
            fine_ruler=a.fine_ruler,
            script=digest(Path(__file__)),
        ),
    )
    scores = []
    for n, (item, row, pred) in enumerate(
        zip(cohort["roster"], rows, preds, strict=True), 1
    ):
        dest = a.out / f"r{n:03}.csv"
        if dest.exists():
            scores.extend(table(dest))
            continue
        gid = item["gid"]
        if row["garment_id"] != gid or pred["garment_id"] != gid:
            raise ValueError("Different garment")
        folder = a.data.joinpath(*gid.split("__"))
        cfg = folder / (folder.name + "_design_params.yaml")
        if digest(cfg) != item["design"]:
            raise ValueError("Different source")
        d = load_yaml(cfg)["design"]
        bounds = [v["sleeve"]["connect_ruffle"]["range"] for v in (d["left"], d)]
        geom = json.loads(row["geometry_text"])
        roles = cap_edges(geom)
        inferred = [
            interpret(geom, pred["text"], side, roles, float("inf"))[0]
            for side in SIDES
        ]
        inferred_mask = "".join(map(str, inferred)) if None not in inferred else ""
        ratios, flags = observed(read(folder / (folder.name + "_specification.json")))
        ruler = "".join(str(int(v)) for v in flags)
        measures = []
        for arm, current in (("plain", (1.0, 1.0)), ("full", (1.4, 1.4))):
            base = old[n, arm, "ruler_6bit"]
            if base["source"] != item["mask"] or base["ruler_mask"] != ruler:
                raise ValueError("Reference flags changed")
            reference = tuple(float(base[k]) for k in ("left_q", "right_q"))
            case = None
            options = [
                ("ruler", ruler),
                ("model", inferred_mask),
                ("source_flags", item["mask"]),
            ]
            if a.fine_ruler:
                fine = "".join(str(measure(geom, side, roles)[0]) for side in SIDES)
                options.append(("fine_ruler", fine))
            for method, mask in options:
                qs = encode_reading(mask, ratios, bounds, 6) if mask else None
                replayed = qs == reference
                if method == "ruler" and not replayed:
                    raise ValueError("Reference packet changed")
                if replayed:
                    rec = {
                        k: base[k]
                        for k in ("repair", "edit", "joint", "repair_mm", "edit_mm")
                    }
                elif qs is None:
                    rec = dict(repair=0, edit=0, joint=0, repair_mm=None, edit_mm=None)
                else:
                    if case is None:
                        case = prepare_actions(a.data, item, received=current)
                    rp, ep = case.grade(qs)
                    rec = dict(
                        repair=rp["full"],
                        edit=ep["full"],
                        joint=rp["full"] * ep["full"],
                        repair_mm=rp["sleeve_mm"],
                        edit_mm=ep["sleeve_mm"],
                    )
                measures.append(
                    dict(
                        rank=n,
                        source=item["mask"],
                        arm=arm,
                        method=method,
                        selected=mask,
                        coverage=int(bool(mask)),
                        receipt_available=base["receipt_available"],
                        record_bits=2 + 6 * mask.count("1") if mask else None,
                        reused_exact_plan=int(replayed),
                        left_q=qs[0] if qs else None,
                        right_q=qs[1] if qs else None,
                        **rec,
                    )
                )
        atomic_table(dest, measures)
        scores.extend(measures)
    atomic_table(a.out / "scores.csv", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "study", "model", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--fine-ruler", action="store_true")
    run(p.parse_args())
