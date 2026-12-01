"""Hide the target cuff of released GCD-MM edits and replay the project's frozen predictors."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path
from statistics import median

import duckdb
from audit_gcdmm_cuff_edits import wrists
from cuff_majority_edit import constrain_width
from edit_repaired_cuff_fullness import circumference, cuff_roster, joints, model_ratio
from grade_after_bilateral_repair import band_edge_observations
from test_frozen_seam_memory import parsed, read_view
from test_seams_after_coordinate_repair import manifests

from sewable.gen.schema import text_to_pattern

SIDES = ("left", "right")


def references(a, ids, ranks):
    splits = json.loads((a.snapshot / "garmentcodedata_datasplit.json").read_bytes())
    paths = defaultdict(list)
    for subset, names in splits.items():
        for path in names:
            paths[Path(path).name].append((subset, path))
    wanted = {i: "/".join(ids[i - 1].split(":")[0].split("__")) for i in ranks}
    conn = duckdb.connect(config={"threads": 1})
    conn.execute("CREATE TEMP TABLE wanted(idx VARCHAR PRIMARY KEY)")
    conn.executemany(
        "INSERT INTO wanted VALUES (?)",
        [(k,) for k in {Path(v).name for v in wanted.values()}],
    )
    pairs = defaultdict(list)
    for k, first, last in conn.execute(
        "SELECT idx, pattern, edited_pattern FROM read_parquet(?) JOIN wanted USING(idx)",
        [str(a.snapshot / "gcd-mm.parquet")],
    ).fetchall():
        pairs[k].append((first, last))
    conn.close()
    refs = {}
    for i, path in wanted.items():
        k = Path(path).name
        for side in SIDES:
            if len(paths[k]) != 1 or paths[k][0][1] != path:
                ref = {"status": "unmatched_split_path"}
            elif len(pairs[k]) != 1 or not all(pairs[k][0]):
                ref = {"status": "missing_or_ambiguous_edit"}
            else:
                old, new = pairs[k][0]
                ref = wrists(
                    a.data / path,
                    json.loads(old),
                    json.loads(new),
                    side,
                    return_reference=True,
                )
            refs[i, side] = {
                **ref,
                "external_split": paths[k][0][0] if len(paths[k]) == 1 else "",
            }
    return refs


def evaluate(record, pred, refs, i):
    eligible = [side for side in SIDES if refs[i, side]["status"] == "scored"]
    if eligible:
        raw = text_to_pattern("{}", geometry_text=record["geometry_text"])[0]
        groups = {side: joints(raw, side) for side in SIDES}
        observations = band_edge_observations(raw, groups.values())
        widths = median(observations)
        lengths = {s: circumference(raw, j[0], 0) for s, j in groups.items()}
        geometry = median(lengths.values()) / widths
        try:
            rel = parsed(pred)
            model = median(model_ratio(rel, top) for top, _ in groups.values())
            fallback = False
        except ValueError:
            model, fallback = geometry, True
    for side in SIDES:
        ref = refs[i, side]
        row = {
            "position": i,
            "side": side,
            "status": ref["status"],
            "external_split": ref["external_split"],
        }
        if side in eligible:
            opened, target, wrist = ref["opening"], ref["target"], ref["wrist"]
            one = lengths[side] / circumference(raw, groups[side][0], 1)
            row.update(
                fallback=int(fallback),
                width_change_mm=ref["width_change_mm"],
                clean_observed=ref["observed_mm"],
                declared=ref["declared_mm"],
                equal=abs(opened - target),
                keep_received=abs(circumference(raw, groups[side][0], 1) - target),
            )
            for key, ratio in (
                ("one_wrist", one),
                ("eight_edges", geometry),
                ("two_predicted", model),
            ):
                row[key] = abs(max(wrist, opened / ratio) - target)
            implied = [
                max(wrist, opened * w / median(lengths.values())) for w in observations
            ]
            predicted = max(wrist, opened / model)
            result, compatible = constrain_width(predicted, implied, wrist)
            all_overlap = max(implied) - min(implied) <= 6.0
            accepted = result if all_overlap else predicted
            row.update(
                constrained=abs(result - target),
                unanimous=abs(accepted - target),
                all_overlap=int(all_overlap),
                unanimous_altered=int(abs(accepted - predicted) > 1e-7),
                majority=int(compatible is not None),
                assumption=int(sum(abs(x - target) <= 3.0 for x in implied) >= 5),
                altered=int(abs(result - predicted) > 1e-7),
            )
        yield row


def run(a):
    if a.fresh_view:
        ranks = set(cuff_roster("fresh", a.roster))
        source = json.loads((a.roster / "protocol.json").read_bytes())
        views = ("fresh-broad" if a.fresh_view == "broad" else "fresh",)
        for path in (a.root / "clean", a.root / "paired_replication128/pred_clean"):
            earlier = json.loads((path / "batch_protocol.json").read_bytes())["ids"]
            if {k.split(":")[0] for k in earlier} & {
                k.split(":")[0] for k in source["ids"]
            }:
                raise ValueError("Fresh garment overlaps an earlier cohort")
    else:
        with a.roster.open() as f:
            ranks = {
                int(r["position"]) for r in csv.DictReader(f) if r["included"] == "1"
            }
        if len(ranks) != (12 if a.replication else 52):
            raise ValueError("Incomplete bilateral cuff roster")
    if a.replication:
        source, clean = read_view(a.root / "paired_replication128/pred_clean", 128)
        original = json.loads((a.root / "clean/batch_protocol.json").read_bytes())[
            "ids"
        ]
        if {k.split(":")[0] for k in original} & {
            k.split(":")[0] for k in source["ids"]
        }:
            raise ValueError("Replication garment overlaps the original cohort")
        views = ("clean", "replication")
    elif not a.fresh_view:
        source, clean = read_view(a.root / "clean", 500)
        views = ("clean", "broad", "original")
    refs = references(a, source["ids"], ranks)
    fields = [
        "view",
        "position",
        "side",
        "external_split",
        "status",
        "fallback",
        "width_change_mm",
        "clean_observed",
        "declared",
        "equal",
        "keep_received",
        "one_wrist",
        "eight_edges",
        "two_predicted",
        "constrained",
        "unanimous",
        "all_overlap",
        "unanimous_altered",
        "majority",
        "assumption",
        "altered",
    ]
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for view in views:
            matched = (
                "replication"
                if a.replication
                else ("broad" if view == "clean" else view)
            )
            ids, predictions, files = manifests(
                a.root, a.roster if a.fresh_view else None, matched
            )
            if ids != source["ids"]:
                raise ValueError("Different frozen records")
            path = files[0] if view == "clean" else files[1]
            if view == "clean":
                predictions = clean
            with path.open() as data:
                for i, (record, rid, pred) in enumerate(
                    zip(
                        islice(map(json.loads, data), len(ids)),
                        ids,
                        predictions,
                        strict=True,
                    ),
                    1,
                ):
                    if record["id"] != rid:
                        raise ValueError("Unmatched frozen file")
                    if i in ranks:
                        for row in evaluate(record, pred, refs, i):
                            w.writerow({"view": view, **row})
            f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "roster", "snapshot", "data", "out"):
        p.add_argument(name, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--replication", action="store_true")
    mode.add_argument(
        "--fresh-view",
        choices=("broad", "sparse"),
        help="Use the fresh view directory in place of the original roster CSV.",
    )
    run(p.parse_args())
