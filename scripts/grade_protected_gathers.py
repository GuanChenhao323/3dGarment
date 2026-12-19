"""Independent rematching and original-address checks for confidence protection."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_protected_gathers import NEW, checks
from free_boundary_lengths import restore
from grade_curve_assignment import score
from grade_stitch_vertex import sealed
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from verify_relative_outlines import tables as three_arm_tables

from sewable.gen.stitch_program import compact

SOURCES = {
    "draw": "draw_conditional_links",
    "material_draw": "draw_material_choice",
    "material_grade": "grade_material_choice",
    "protected_draw": "draw_protected_gathers",
    "material_stages": "material_stages",
    "grade_outlines": "grade_relative_outlines",
}
BASE = ("free", "median", "declared")
CONTRASTS = (("restore", "declared"), ("protect", "restore"), ("protect", "declared"))


def verify_source(src, sig):
    new = src["protected_draw"]
    old = src["material_draw"]
    previous = src["material_grade"]
    stage = src["material_stages"]
    if (
        new["input"] != sig["material_draw"]
        or old["input"] != sig["draw"]
        or any(previous["input"][k] != sig[k] for k in ("draw", "material_draw"))
        or any(
            stage["input"][k] != sig[k]
            for k in ("grade_outlines", "draw", "material_draw")
        )
        or set(new["entries"]) - set(NEW)
        or set(new["owners"]) != set(NEW)
    ):
        raise ValueError("Mixed archives")
    free, req = checks(old, src["draw"])
    entries = {**old["entries"], **new["entries"]}
    owners = {**old["owners"], **new["owners"]}
    if len({compact(e["rules"]) for e in entries.values()}) != len(entries):
        raise ValueError("Duplicate projection")
    for k in NEW:
        row = entries[owners[k]]
        if row["rules"] != req[k] or row["closed"]["vectors"] != free["vectors"]:
            raise ValueError("Changed commands or drawing")
    return free, entries, owners


def grade(src, free, ref):
    old = src["material_grade"]
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    truth = reference(ref)
    targets = expected(*truth)
    result = {}
    for k, row in src["protected_draw"]["entries"].items():
        item = {
            "rules": row["rules"],
            "solution": row["solution"],
            "drawing": row["closed"]["drawing"],
        }
        z, raw, proof = score(
            item, free, ref, target, truth, targets, old["scores"]["free"]
        )
        result[k] = {"score": z, "raw": raw, "proof": proof}
    return result


def pinned(entry, ops):
    d = entry["closed"]["drawing"]
    if d["status"] != "ok" or entry["solution"]["status"] != "ok":
        return set()
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    q = restore(p, **entry["solution"]["step"])
    return {i for i, op in enumerate(ops) if residual(q, op) <= 3}


def compare(before, after, sides, left, right):
    if len(before) != len(after):
        raise ValueError("Mismatched requests")
    edits = {i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b}
    if any(bool(before[i]) == bool(after[i]) for i in edits):
        raise ValueError("Replaced a multiplier")
    changed = {i for i, (j, _) in enumerate(sides) if j in edits}
    actual = {i for i in changed if sides[i][1] is not None}

    def correct(lst):
        return sum(
            bool(lst[j]) and lst[j][1] == side for i in actual for j, side in [sides[i]]
        )

    return {
        "touched": int(bool(edits)),
        "matched_design": int(bool(changed)),
        "true_design": int(bool(actual)),
        "switches": len(edits),
        "matched": len(changed),
        "true_sites": len(actual),
        "donor_before": correct(before),
        "donor_after": correct(after),
        "true_before": len(actual & left),
        "true_after": len(actual & right),
        "true_gain": len(actual & (right - left)),
        "true_loss": len(actual & (left - right)),
        "local_gain": len(changed & (right - left)),
        "local_loss": len(changed & (left - right)),
        "other_gain": len((right - left) - changed),
        "other_loss": len((left - right) - changed),
    }


def evaluate(src, sig, ref, stored=None):
    free, entries, owners = verify_source(src, sig)
    fresh = grade(src, free, ref) if stored is None else stored["fresh"]
    if set(fresh) != set(src["protected_draw"]["entries"]):
        raise ValueError("Missing grades")
    old = src["material_grade"]
    scores = {k: old["scores"][k] for k in BASE}
    raw = {k: old["raw"][k] for k in BASE}
    for k in NEW:
        j = owners[k]
        scores[k] = fresh[j]["score"] if j in fresh else old["scores"][j]
        raw[k] = fresh[j]["raw"] if j in fresh else old["raw"][j]
    stage = src["material_stages"]
    ops = src["grade_outlines"]["proof"]["free"]["ops"]
    stitches = entries["free"]["closed"]["drawing"]["geometry"]["stitches"]
    sides = []
    for op, tag in zip(ops, stage["labels"], strict=True):
        j = tag["index"]
        a, b = stitches[j][:2]
        if pair(a, b) != pair(*op[1:3]) or op[0] != tag["kind"]:
            raise ValueError("Changed address")
        sides.append((j, int(tuple(a) != tuple(op[1])) if op[0] == "gather" else None))
    pinned_by = {
        j: set(stage["arms"][j]["final"]) for j in src["material_draw"]["entries"]
    }
    pinned_by.update({j: pinned(entries[j], ops) for j in fresh})
    diagnostics = {}
    for k, c in CONTRASTS:
        a, b = owners[k], owners[c]
        x = compare(
            entries[b]["rules"], entries[a]["rules"], sides, pinned_by[b], pinned_by[a]
        )
        for name in ("verified", "joint", "complete", "t2", "t1_fail"):
            x[name + "_gain"] = int(scores[k][name] > scores[c][name])
            x[name + "_loss"] = int(scores[k][name] < scores[c][name])
        if not x["touched"] and scores[k] != scores[c]:
            raise ValueError("Different result under identical commands")
        diagnostics[k + "_" + c] = x
    return {
        "scores": scores,
        "raw": raw,
        "fresh": fresh,
        "effects": diagnostics,
        "tags": old["tags"],
        "target": old["target"],
    }


def tables(rows, first):
    out = {}
    for control in BASE:
        names = {"free": control, "individual": "restore", "relative": "protect"}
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
                for key in ("method", "control"):
                    if key in item:
                        item[key] = names[item[key]]
                if control == "free" or control in (
                    item["method"],
                    item.get("control"),
                ):
                    out.setdefault("gprotect_" + file, []).append(item)
    summary = []
    for k, c in CONTRASTS:
        key = k + "_" + c
        for tag in ("all", "complete", "incomplete", "exposed", "unseen"):
            group = [
                r["effects"][key]
                for r in rows
                if tag == "all"
                or (
                    tag in ("complete", "incomplete")
                    and r["scores"]["free"]["complete"] == int(tag == "complete")
                )
                or (tag == "exposed" and r["effects"][key]["true_design"])
                or (tag == "unseen" and tag in r["tags"])
            ]
            total = {f: sum(x[f] for x in group) for f in rows[0]["effects"][key]}
            summary.append(
                dict(method=k, control=c, support=tag, n=len(group), **total)
            )
    out["gprotect_switches.csv"] = summary
    return out


def run(root, paired, refs, first, published, recompute):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta, files = {}, {}
    for k, v in SOURCES.items():
        meta[k], files[k] = inputs(root / k, "all", v)
    h = digest(paired / "paired.json")
    grade_meta = meta["material_grade"]
    new = meta["protected_draw"]
    origin = {k: digest(root / k / "all/done.json") for k in SOURCES}
    if not (
        grade_meta["paired"] == h == new["paired"]
        and grade_meta["refs"] == digest(refs)
        and new["plan"] == digest(Path("docs/protect-gathers.md"))
        and grade_meta["origin"]["material_draw"]
        == origin["material_draw"]
        == new["origin"]
    ):
        raise ValueError("Study inputs")
    info = {
        "code": digest(Path(__file__)),
        "paired": h,
        "refs": grade_meta["refs"],
        "plan": new["plan"],
        "origin": origin,
        "modules": grade_meta["modules"],
        "helpers": {
            **grade_meta["helpers"],
            **new["helpers"],
            **signature(tuple(SOURCES.values())),
        },
    }
    out = root / "protected_grade"
    if published or recompute:
        old, archive = inputs(out, "all", "grade_protected_gathers")
        if old != info:
            raise ValueError("Changed inputs")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", info)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    truth = cohort(paired, refs)
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: ff[name] for k, ff in files.items()}
        src = {k: checked(root / k, ff, i) for k, ff in files.items()}
        stored = checked(out, archive, i) if published else None
        result = evaluate(src, sig, truth[i - 1], stored)
        row = json.loads(compact({"rank": i, "input": sig, "source": stamp, **result}))
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        if published or recompute:
            if checked(out, archive, i) != row:
                raise ValueError("Replay drift")
        else:
            record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append({k: v for k, v in row.items() if k not in ("fresh", "raw")})
        if i % 50 == 0:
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
