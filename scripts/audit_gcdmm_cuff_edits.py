"""Check local cuff completion against published GCD-MM edits, using a bounded prefix."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
import yaml
from assets.bodies.body_params import BodyParameters
from edit_repaired_cuff_fullness import circumference, joints

from sewable.core.pattern import load_garmentcode

LIMIT = 8192


def has_band(panels, side):
    return all(f"sl_{side}_cuff_{half}" in panels for half in ("f", "b"))


def sizes(spec, side):
    cut = load_garmentcode(spec)
    upper = joints(cut, side)[0]
    return tuple(circumference(cut, upper, k) for k in (0, 1))


def wrists(path, raw, target, side, *, return_reference=False):
    old, new = (has_band(p["panels"], side) for p in (raw, target))
    if not old or not new:
        return {
            "status": {
                (False, False): "absent",
                (True, False): "removed",
                (False, True): "added",
            }[old, new]
        }
    sid = path.name
    release = json.loads((path / (sid + "_specification.json")).read_bytes())
    prop = release["properties"]
    first, last = ({"pattern": p, "properties": prop} for p in (raw, target))
    design = yaml.safe_load((path / (sid + "_design_params.yaml")).read_bytes())[
        "design"
    ]
    if design["left"]["enable_asym"]["v"]:
        return {"status": "asymmetric_source"}
    try:
        source = sizes(release, side)
        l0, w0 = sizes(first, side)
        l1, w1 = sizes(last, side)
    except ValueError as exc:
        return {"status": "unsupported_cuff", "reason": str(exc)}
    mismatch = max(abs(source[0] - l0), abs(source[1] - w0))
    if mismatch > 0.1:
        return {"status": "source_mismatch", "mismatch_mm": mismatch}
    wrist = BodyParameters(str(path / (sid + "_body_measurements.yaml")))["wrist"] * 10
    nominal = design["sleeve"]["cuff"]["top_ruffle"]["v"]
    scores = {
        "status": "scored",
        "mismatch_mm": mismatch,
        "old_gather": l0 / w0,
        "new_gather": l1 / w1,
        "width_change_mm": w1 - w0,
        "sleeve_change_mm": l1 - l0,
        "keep_mm": abs(w0 - w1),
        "equal_mm": abs(l1 - w1),
        "observed_mm": abs(max(wrist, l1 * w0 / l0) - w1),
        "declared_mm": abs(max(wrist, l1 / nominal) - w1),
    }
    if return_reference:
        scores.update(opening=l1, target=w1, wrist=wrist)
    return scores


def run(a):
    archive = str(a.snapshot / "gcd-mm.parquet")
    split = json.loads((a.snapshot / "garmentcodedata_datasplit.json").read_bytes())
    paths = defaultdict(list)
    for view, names in split.items():
        for name in names:
            paths[Path(name).name].append((view, name))
    conn = duckdb.connect(config={"threads": 1})
    text_upper = LIMIT
    if a.held_out_sleeves:
        text_upper = conn.execute(
            "SELECT num_rows FROM parquet_file_metadata(?)", [archive]
        ).fetchone()[0]
    metadata = conn.execute(
        "SELECT file_row_number, idx, edit_instruction FROM read_parquet(?, file_row_number=true) "
        "WHERE file_row_number < ? ORDER BY file_row_number",
        [archive, text_upper],
    ).fetchall()
    counts = Counter(k for _, k, _ in metadata)
    selected = {
        k: paths[k][0][1]
        for row_number, k, text in metadata
        if text
        and len(paths[k]) == 1
        and paths[k][0][0] == "test"
        and counts[k] == 1
        and (
            not a.held_out_sleeves or (row_number >= LIMIT and "sleeve" in text.lower())
        )
    }
    if not selected:
        raise ValueError("No uniquely matched external test designs")
    conn.execute("CREATE TEMP TABLE wanted(idx VARCHAR PRIMARY KEY)")
    conn.executemany("INSERT INTO wanted VALUES (?)", [(i,) for i in selected])
    data = conn.execute(
        "SELECT file_row_number, idx, edit_instruction, pattern, edited_pattern "
        "FROM read_parquet(?, file_row_number=true) JOIN wanted USING (idx) "
        "WHERE file_row_number >= ? AND file_row_number < ? ORDER BY file_row_number",
        [archive, LIMIT if a.held_out_sleeves else 0, text_upper],
    )
    fields = [
        "row",
        "side",
        "sleeve_text",
        "status",
        "reason",
        "mismatch_mm",
        "old_gather",
        "new_gather",
        "width_change_mm",
        "sleeve_change_mm",
        "keep_mm",
        "equal_mm",
        "observed_mm",
        "declared_mm",
    ]
    seen = set()
    with a.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        while batch := data.fetchmany(8):
            for index, k, text, old, new in batch:
                if k in seen:
                    raise ValueError("Repeated test identifier")
                seen.add(k)
                for side in ("left", "right"):
                    if old and new:
                        measured = wrists(
                            a.data / selected[k], json.loads(old), json.loads(new), side
                        )
                    else:
                        measured = {"status": "missing_pattern"}
                    writer.writerow(
                        {
                            "row": index,
                            "side": side,
                            "sleeve_text": int("sleeve" in text.lower()),
                            **measured,
                        }
                    )
            f.flush()
    conn.close()
    if seen != set(selected):
        raise ValueError("Incomplete registered selection")
    print(len(metadata), len(seen))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "data", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--held-out-sleeves", action="store_true")
    run(p.parse_args())
