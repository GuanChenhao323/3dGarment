"""Cross original and filtered stitch sets with both solved geometries on T2 switches."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from exempt_seams import DRAW, VALID, archive, vertices
from grade_exempt_seams import restore
from grade_supported_links import METHODS, PLAN
from paired_fallback import score
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from project_stitch_addresses import answers
from score_coupled_images import cohort
from score_stitch_program import checked as inspect
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature

from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

SPEC = Path("docs/filtered-t2.md")
NAMES = ("joint", "delete", "motion", "either")
COUNTS = (
    "old_failure_subset",
    "fallback_only",
    "fallback_incomplete",
    "fallback_moved",
    "incomplete",
    "verified",
    "moved",
    "removed_matched",
    "removed_unmatched",
)


def classify(before, after, deleted, moved):
    if before == after or any(x not in (0, 1) for x in (before, after, deleted, moved)):
        raise ValueError("Not a T2 switch")
    return NAMES[int(deleted == after) + 2 * int(moved == after)]


def prepare(text, arm, truth):
    p = parse_output(text, arm)[0]
    g, info = intent_transfer(p, *truth)
    matches = {pair(*x[1:3]) for x in matched_ops(g)}
    keys = {pair(s.a, s.b) for s in p.stitches}
    bindings = {
        pair(s.a, s.b): r["gt"]
        for s, r in zip(p.stitches, info["per_stitch"], strict=True)
    }
    if (
        info["n_declared"]
        or len(keys) != len(p.stitches)
        or len(matches) != info["n_gt_match"]
    ):
        raise ValueError("Unstable correspondence")
    return p, g, matches, keys, bindings


def cross(earlier, later, old, new, u, v):
    p, g, matched, keys, links = earlier
    q, h, remain, kept, after = later
    if (
        not kept < keys
        or compact(vertices(p)) != compact(vertices(q))
        or remain != (kept & matched)
        or any(links[k] != after[k] for k in kept)
        or len(matched) != old["matched"]
        or len(remain) != new["matched"]
    ):
        raise ValueError("Retained map changed")
    a = restore(p, u)
    b = restore(q, v)
    base = score(a, g, matched, keys)
    result = score(b, h, remain, kept)
    if base["t2"] != old["t2"] or result["t2"] != new["t2"]:
        raise ValueError("Original verdict drift")
    deleted = score(restore(q, u), h, remain, kept)["t2"]
    motion = score(restore(p, v), g, matched, keys)["t2"]
    state = classify(old["t2"], new["t2"], deleted, motion)
    _, valid, seen = inspect(a, g)
    failed = seen - valid
    removed = keys - kept
    moved = int(compact(u["vertices"]) != compact(v["vertices"]))
    subset = int(bool(failed) and failed <= removed and bool(deleted))
    fallback = int(subset and failed.isdisjoint(matched) and base["fallback_only"])
    if fallback and state not in ("delete", "either"):
        raise ValueError("Invalid explanation")
    return {
        "state": state,
        "direction": "gain" if new["t2"] else "loss",
        "old_failure_subset": subset,
        "fallback_only": fallback,
        "fallback_incomplete": fallback * (1 - new["complete"]),
        "fallback_moved": fallback * moved,
        "incomplete": 1 - new["complete"],
        "verified": new["verified"],
        "moved": moved,
        "removed_matched": len(removed & matched),
        "removed_unmatched": len(removed - matched),
        "delete_t2": deleted,
        "motion_t2": motion,
    }


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Wrong denominator")
    counts = []
    for m in METHODS:
        for direction in ("gain", "loss"):
            part = [
                r["switches"][m]
                for r in rows
                if m in r["switches"] and r["switches"][m]["direction"] == direction
            ]
            groups = {s: sum(r["state"] == s for r in part) for s in NAMES}
            if sum(groups.values()) != len(part):
                raise ValueError("Wrong partition")
            counts.append(
                dict(
                    method=m,
                    direction=direction,
                    n=len(part),
                    **groups,
                    **{k: sum(r[k] for r in part) for k in COUNTS},
                )
            )
    return {"named8_cross.csv": counts}


def run(root, data, validation, draw, refs, first, published):
    private(root)
    plan = root / "named8_plans"
    grade = root / "named8_grade"
    out = root / "named8_cross"
    a, af = inputs(plan, "all", "project_supported_links")
    b, bf = inputs(grade, "all", "grade_supported_links")
    d, df = inputs(draw, "all", "project_stitch_addresses")
    cases, texts, h = answers(data, validation, False)
    if not (
        digest(plan / "all/done.json") == PLAN == b["inputs"][0]
        and h == VALID
        and digest(draw / "all/done.json") == a["draw"] == DRAW
        and b["inputs"][-2:] == [digest(data / "paired.json"), digest(refs)]
        and (grade / "all/named8_switches.csv").read_bytes()
        == Path("reports/named8_switches.csv").read_bytes()
    ):
        raise ValueError("Wrong source")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "inputs": [PLAN, DRAW, digest(grade / "all/done.json")],
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **d["helpers"],
            **signature(
                (
                    "grade_supported_links",
                    "grade_exempt_seams",
                    "paired_fallback",
                    "t2_reversal",
                )
            ),
        },
    }
    if not first:
        prev, idx = inputs(out, "all" if published else "first", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Study drift")
    refs_by_id = cohort(data, refs)
    rows = []
    pilot = set()
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        t = checked(grade, bf, i)
        changes = [m for m in METHODS if t["old"][m]["t2"] != t["named"][m]["t2"]]
        if changes and len(pilot) < 8:
            pilot.add(i)
        if first and i not in pilot and i > 8:
            if len(pilot) >= 8:
                break
            continue
        v = checked(plan, af, i)
        if (
            v["input"][1] != df[name]
            or t["input"][0] != af[name]
            or cases[i - 1]["garment_id"] != refs_by_id[i - 1]["garment_id"]
        ):
            raise ValueError("Input drift")
        results = {}
        if changes:
            truth = reference(refs_by_id[i - 1])
            d = checked(draw, df, i)
            prep = {}
            for m in changes:
                arm, k = m.split("_")
                fresh = v["arms"][arm]
                if not fresh:
                    raise ValueError("Changed grade on unchanged plan")
                if arm not in prep:
                    prep[arm] = (
                        prepare(texts[arm][i - 1], arm, truth),
                        prepare(fresh["text"], arm, truth),
                    )
                before = archive(d["drawings"][arm]["variants"], k)
                after = archive(fresh["drawing"]["variants"], k)
                results[m] = cross(
                    *prep[arm], t["old"][m], t["named"][m], before, after
                )
        row = {"rank": i, "input": [df[name], af[name], bf[name]], "switches": results}
        if (
            not first
            and (published or i <= 8 or i in pilot)
            and checked(out, idx, i) != {**row, "source": digest(out / "protocol.json")}
        ):
            raise ValueError("Changed case")
        rows.append(row)
    tab = {} if first else tables(rows)
    if published:
        for name, v in tab.items():
            if (
                not render(v)
                == (out / "all" / name).read_bytes()
                == (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Changed report")
        print("Verified crossed T2 results")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    files = {}
    stamp = digest(out / "protocol.json")
    for r in rows:
        name = f"case_{r['rank']:03d}.json"
        record_json(out / name, {"source": stamp, **r})
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files, tab)
    for name in tab:
        print(name, digest(out / "all" / name))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "validation", "draw", "refs"):
        ap.add_argument(k, type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--first", action="store_true")
    group.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
