"""Correct legacy drape endpoints using the flat seam of the actual connected edit."""

import argparse
import csv
from pathlib import Path

import yaml
from bound_sleeve_tape import load
from edit_matched_cap_intents import read
from measure_front_edit_disagreement import file_functions
from native_stitch_indices import load_indexed_native
from test_draped_underarm_tape import infer, locate, outer_key, underarm_key


def connected_lengths(spec, keys):
    pat, indexed = load_indexed_native(spec)
    out = {}
    for name, key in keys.items():
        stitch = indexed[locate(spec, key)]
        ref = next(r for r in (stitch.a, stitch.b) if r[0] == key[0])
        out[name] = float(pat.edge(ref).length())
    return out


def evaluate(a, gid, keys, sheets):
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    outputs, grade = file_functions(a, gid)
    src = outputs(1.2)[0]
    lower = underarm_key(src, arm)
    roles = {"underarm": lower, "outer": outer_key(src, lower)}
    ends = [connected_lengths(outputs(r)[0], roles) for r in (1.0, 1.2)]
    for k in keys:
        truth = float(k[2])
        rows = {name: sheet[k] for name, sheet in sheets.items()}
        for method in ("connected_flat", "transport"):
            pairs = {}
            for name, row in rows.items():
                pair = [v[name] for v in ends]
                if method == "transport":
                    for i, tag in enumerate(("low", "high")):
                        draped = row[f"draped_{tag}_mm"]
                        pair[i] = (
                            pair[i] + float(draped) - float(row[f"flat_{tag}_mm"])
                            if draped
                            else None
                        )
                pairs[name] = pair

            contrasts = {
                name: -1 if None in vals else abs(vals[1] - vals[0])
                for name, vals in pairs.items()
            }
            chosen = max(("underarm", "outer"), key=contrasts.get)
            grades = {}
            estimates = {}
            for name, row in rows.items():
                value = infer(
                    float(row["tape_mm"]) if row["tape_mm"] else None, *pairs[name]
                )
                estimates[name] = value
                grades[name] = grade(value, truth) if value is not None else (None, 0)
            est = estimates[chosen]
            binary = None if est is None else (1.2 if est > 1.1 else 1.0)
            yield {
                "cohort": k[0],
                "design": k[1],
                "ratio": k[2],
                "repeat": k[3],
                "method": method,
                "selected": chosen,
                "accepted": rows[chosen]["accepted"],
                "underarm_low_mm": pairs["underarm"][0],
                "underarm_high_mm": pairs["underarm"][1],
                "outer_low_mm": pairs["outer"][0],
                "outer_high_mm": pairs["outer"][1],
                "reading_mm": rows[chosen]["tape_mm"],
                "choice": est,
                "error_mm": grades[chosen][0],
                "joint": grades[chosen][1],
                "fixed_underarm": grades["underarm"][1],
                "fixed_outer": grades["outer"][1],
                "binary_choice": binary if k[0] == "remaining" else None,
                "binary_joint": (grade(binary, truth)[1] if binary is not None else 0)
                if k[0] == "remaining"
                else None,
            }


def run(a):
    a.references = a.root / "references"
    used = set()
    for fold, suffix in (
        ("original", "field_interior_replay"),
        ("replication", "midpoint_replication/fields"),
        ("remaining", "midpoint_replication/fields"),
    ):
        a.fields = a.root / suffix
        ids = (
            sorted(set(read(a.root / "images/summary.json")) - used)
            if fold == "remaining"
            else read(a.fields / "protocol.json")["cases"]
        )
        used.update(ids)
        stems = (
            ("underarm_remaining", "outer_remaining")
            if fold == "remaining"
            else ("underarm_tape", "outer_tape")
        )
        sheets = {
            s: load(a.scores / (stem + ".csv"))
            for s, stem in zip(("underarm", "outer"), stems, strict=True)
        }
        if sheets["underarm"].keys() != sheets["outer"].keys():
            raise ValueError("Changed taping roster")
        for rank, gid in enumerate(ids, 1):
            keys = [k for k in sheets["underarm"] if k[:2] == (fold, str(rank))]
            if len(keys) != (4 if fold == "remaining" else 10):
                raise ValueError("Incomplete observation roster")
            yield from evaluate(a, gid, keys, sheets)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "scores", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = list(run(a))
    if len(rows) != 192:
        raise ValueError("Incomplete feedback replay")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
