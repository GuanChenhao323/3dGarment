"""Grade frozen commands against independent development references and old Free receipts."""

import argparse
import base64
import json
import zlib
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_material_choice import ARMS
from draw_port_stream import checked
from grade_curve_assignment import score
from grade_stitch_vertex import sealed
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from train_material_choice import MODES, decide, rules
from verify_relative_outlines import tables as three_arm_tables

from sewable.gen.stitch_program import compact

SOURCES = {
    "draw": "draw_conditional_links",
    "curve_grade": "grade_curve_assignment",
    "material_draw": "draw_material_choice",
}


def validate(drawing, base):
    owners = drawing["owners"]
    entries = drawing["entries"]
    if (
        set(owners) != set(ARMS)
        or set(entries) != set(owners.values())
        or owners["free"] != "free"
    ):
        raise ValueError("Missing comparison")
    block = base["drawings"][base["owners"]["joint"]]
    old = block["entries"]["separate"]
    free = block["free"]
    decoded = {"free": old["rules"]}
    for m in MODES:
        raw = drawing["probability"][m]
        binary = zlib.decompress(base64.b64decode(raw["f32le"], validate=True))
        p = torch.from_numpy(
            np.frombuffer(binary, dtype="<f4").copy().reshape(raw["shape"])
        )
        pick, med, val = decide(p, torch.tensor(free["before"], dtype=torch.double))
        if val.tolist() != raw["value"]:
            raise ValueError("Altered utility")
        decoded[m] = rules(pick)
        if m == "declared":
            decoded["median"] = rules(med)
    for k in ARMS:
        entry = entries[owners[k]]
        if (
            entry["rules"] != decoded[k]
            or entry["closed"]["vectors"] != free["vectors"]
            or entry["closed"]["before"] != free["before"]
        ):
            raise ValueError("Changed commands or proposal")
        if k == "free" and (
            entry["closed"]["drawing"] != old["drawing"]
            or entry["solution"] != old["solution"]
        ):
            raise ValueError("Changed original")
    return free, decoded


def counts(decoded):
    result = {}
    for k, lst in decoded.items():
        v = {
            "gathers": sum(bool(x) for x in lst),
            "seams": len(lst),
            "changed": 0,
            "added": 0,
            "removed": 0,
            "reversed": 0,
            "amount": 0,
        }
        for a, b in zip(lst, decoded["free"], strict=True):
            if a == b:
                continue
            v["changed"] += 1
            field = (
                "added"
                if not b
                else "removed"
                if not a
                else "reversed"
                if a[1] != b[1]
                else "amount"
            )
            v[field] += 1
        result[k] = v
    return result


def evaluate(new, prev, free, ref, rank):
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    truth = reference(ref)
    ops = expected(*truth)
    top = prev["scores"]["free"]
    raw, proofs, scores = {}, {}, {}
    for k, entry in new["entries"].items():
        # After the pilot only reuse Free on the identical drawing, requests and solution.
        if k == "free" and rank not in PILOT:
            scores[k] = top
            raw[k] = prev["raw"][k]
            proofs[k] = {"archive": "curve_grade"}
            continue
        item = {
            "drawing": entry["closed"]["drawing"],
            "rules": entry["rules"],
            "solution": entry["solution"],
        }
        z, r, proof = score(item, free, ref, target, truth, ops, top)
        if k == "free" and (z != top or r != prev["raw"]["free"]):
            raise ValueError("Changed Free outcome")
        scores[k] = z
        raw[k] = r
        proofs[k] = proof
    owners = new["owners"]
    return {
        "scores": {k: scores[owners[k]] for k in ARMS},
        "raw": {k: raw[owners[k]] for k in ARMS},
        "proof": proofs,
    }


def tables(rows, first):
    reports = {}
    for other in ("measured", "median"):
        names = {"free": "free", "relative": "declared", "individual": other}
        mapped = [
            {
                "tags": r["tags"],
                "target": r["target"],
                "scores": {u: r["scores"][v] for u, v in names.items()},
            }
            for r in rows
        ]
        for file, items in three_arm_tables(mapped, first).items():
            for item in items:
                for field in ("method", "control"):
                    if field in item:
                        item[field] = names[item[field]]
                if other == "measured" or other in (
                    item["method"],
                    item.get("control"),
                ):
                    reports.setdefault("mchoice_" + file, []).append(item)
    movement = []
    for tag in ("all", "unseen"):
        sel = [r for r in rows if tag in r["tags"]]
        if not sel:
            continue
        for k in ARMS:
            total = {
                f: sum(r["counts"][k][f] for r in sel) for f in sel[0]["counts"][k]
            }
            before = {f: sum(r["raw"][k][f] for r in sel) for f in sel[0]["raw"][k]}
            for field in ("iou_ppm", "f1_ppm"):
                before[field] = round(before[field] / len(sel))
            movement.append(
                {
                    "support": tag,
                    "method": k,
                    "n": len(sel),
                    **total,
                    **{"initial_" + f: v for f, v in before.items()},
                }
            )
    reports["mchoice_commands.csv"] = movement
    return reports


def run(root, paired, refs, first, published, recompute):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta, files = {}, {}
    for k, v in SOURCES.items():
        meta[k], files[k] = inputs(root / k, "all", v)
    h = digest(paired / "paired.json")
    grade = meta["curve_grade"]
    new = meta["material_draw"]
    origin = {k: digest(root / k / "all/done.json") for k in SOURCES}
    if not (
        grade["paired"] == h == new["paired"]
        and grade["refs"] == digest(refs)
        and new["plan"] == digest(Path("docs/material-choice.md"))
        and new["fit"] == digest(root / "material_fit/full/done.json")
        and grade["sources"]["draw"] == origin["draw"] == new["origin"]
    ):
        raise ValueError("Unpaired inputs")
    info = {
        "code": digest(Path(__file__)),
        "paired": h,
        "refs": grade["refs"],
        "plan": new["plan"],
        "origin": origin,
        "modules": grade["modules"],
        "helpers": {
            **grade["helpers"],
            **new["helpers"],
            **signature(tuple(SOURCES.values())),
        },
    }
    out = root / "material_grade"
    if published or recompute:
        old, archive = inputs(out, "all", "grade_material_choice")
        if old != info:
            raise ValueError("Grading drift")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", info)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    truth = cohort(paired, refs)
    rows = []
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: ff[name] for k, ff in files.items()}
        base, prev, drawing = [checked(root / k, files[k], i) for k in SOURCES]
        if prev["input"]["draw"] != drawing["input"] or drawing["input"] != sig["draw"]:
            raise ValueError("Mixed drawings")
        free, decoded = validate(drawing, base)
        head = {
            "rank": i,
            "source": stamp,
            "input": sig,
            "tags": prev["tags"],
            "target": prev["target"],
            "counts": counts(decoded),
        }
        if published:
            stored = checked(out, archive, i)
            if (
                stored["scores"]["free"] != prev["scores"]["free"]
                or stored["raw"]["free"] != prev["raw"]["free"]
                or set(stored["scores"]) != set(ARMS)
                or set(stored["proof"]) != set(drawing["entries"])
            ):
                raise ValueError("Broken control")
            result = {k: stored[k] for k in ("scores", "raw", "proof")}
        else:
            result = evaluate(drawing, prev, free, truth[i - 1], i)
        row = json.loads(compact({**head, **result}))
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        if published or recompute:
            if checked(out, archive, i) != row:
                raise ValueError("Changed score")
        else:
            record_json(out / name, row)
        rows.append({k: row[k] for k in ("tags", "target", "scores", "raw", "counts")})
        saved[name] = digest(out / name)
        if i % 25 == 0:
            print("checked", i, flush=True)
    part = "first" if first else "all"
    reports = tables(rows, first)
    if not published and not recompute:
        finish(out, part, saved.copy(), reports)
    for name, data in reports.items():
        f = out / part / name
        if f.read_bytes() != render(data) or (
            (published or recompute)
            and f.read_bytes() != Path("reports", name).read_bytes()
        ):
            raise ValueError("Table drift")
        saved[part + "/" + name] = digest(f)
        print(name, digest(f))
    if saved != sealed(out, part):
        raise ValueError("Manifest drift")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    for k in ("first", "published", "recompute"):
        mode.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
