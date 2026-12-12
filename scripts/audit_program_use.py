"""Does the program change a delivered drawing beyond projecting every seam to equality?"""

import argparse
from pathlib import Path

from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from replay_t2_sources import read_inputs
from summarize_visual_mates import write

from sewable.gen.stitch_program import expand

FIELDS = (
    "valid",
    "failed",
    "predicted",
    "equal",
    "ease",
    "gather",
    "uses_non_equal",
    "matched",
    "any_matched",
    "ref_non_equal",
    "matched_pred_non_equal",
    "correct_non_equal",
    "wrong_side",
    "false_non_equal",
    "missed_non_equal",
    "unmatched_non_equal",
    "comparable",
    "same_vertices",
    "different_vertices",
    "moved",
    "fixed_vs_equal",
    "harmed_vs_equal",
    "stable_added",
    "stable_lost",
    "directed_added",
    "directed_lost",
)


def compare(ops, truth, base, chosen, trace):
    row = dict.fromkeys(FIELDS, 0)
    row.update(valid=int(chosen["valid"]), failed=1 - int(chosen["valid"]))
    if ops is None:
        if row["valid"]:
            raise ValueError("Missing program")
        return row
    by = {pair(a, b): (kind, tuple(a)) for kind, a, b, *_ in ops}
    seen = {pair(a, b): (kind, tuple(a)) for kind, a, b, *_ in truth}
    if len(by) != len(ops) or len(seen) != len(truth) or not seen.keys() <= by.keys():
        raise ValueError("Ambiguous identities")
    row.update(predicted=len(ops), matched=len(truth), any_matched=int(bool(truth)))
    for k, (kind, a) in by.items():
        row["equal" if kind == "seam_equal" else kind] += 1
        typed = kind != "seam_equal"
        if k not in seen:
            row["unmatched_non_equal"] += int(typed)
            continue
        gt, b = seen[k]
        row["matched_pred_non_equal"] += int(typed)
        row["ref_non_equal"] += int(gt != "seam_equal")
        row["correct_non_equal"] += int(typed and gt == kind and a == b)
        row["wrong_side"] += int(typed and gt == kind and a != b)
        row["false_non_equal"] += int(typed and gt == "seam_equal")
        row["missed_non_equal"] += int(not typed and gt != "seam_equal")
    row["uses_non_equal"] = int(row["equal"] < len(ops))
    for k in ("stable", "directed"):
        metric = "stable_cut" if k == "stable" else k
        diff = chosen[metric] - base[metric]
        row[k + "_added"] = max(diff, 0)
        row[k + "_lost"] = max(-diff, 0)
    if base["valid"] and chosen["valid"]:
        e = trace["equal"]
        p = trace["visual_program"]
        changed = e["vertices"] != p["vertices"]
        if not row["uses_non_equal"] and changed:
            raise ValueError("Same rules moved geometry differently")
        good = set(e["bad"]) - set(p["bad"])
        bad = set(p["bad"]) - set(e["bad"])
        if (not changed and (good or bad)) or not (good | bad) <= set(
            range(len(truth))
        ):
            raise ValueError("Invalid changed residual")
        row.update(
            comparable=1,
            same_vertices=int(not changed),
            different_vertices=int(changed),
            moved=int(bool(p["vertices"])),
            fixed_vs_equal=len(good),
            harmed_vs_equal=len(bad),
        )
    return row


def audit(kind, case, drawing, rules):
    if case["rank"] != drawing["rank"] or rules["rank"] != case["rank"]:
        raise ValueError("Rank")
    if kind == "joint":
        scores = case["program"]
        info = case["audit"]["program"]
        if info["outcome"] == "shared":
            info = case["audit"]["geometry"]
        trace = info.get("base", {}).get("trace", {})
        base = scores["independent_equal"]
        chosen = scores["independent_visual_program"]
    else:
        scores = case["legal"]["program"] if kind == "serial" else case["program"]
        trace = case["paths"][
            case["paths"]["legal_program_source"] if kind == "serial" else "program"
        ]["trace"]
        base = scores["equal"]
        chosen = scores["visual_program"]
    ops = (
        expand(drawing["geometry"], rules["visual_program"])
        if drawing["status"] == "ok"
        else None
    )
    return compare(ops, trace.get("oracle", []), base, chosen, trace)


def run(kind, pred, grade, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    tables, n = read_inputs(kind, pred, grade, first)
    rows = []
    for i, (drawing, rule) in enumerate(tables["program"][:n], 1):
        path = grade / f"case_{i:03d}.json"
        case = read(path)
        if case["rank"] != i:
            raise ValueError("Wrong rank")
        rows.append(
            {
                "rank": i,
                "source": digest(path),
                "unseen": case["unseen"],
                **audit(kind, case, drawing, rule),
            }
        )
    if n == 500 and sum(r["unseen"] for r in rows) != 111:
        raise ValueError("Support")
    table = []
    for s in ("total", "seen", "unseen"):
        sub = [r for r in rows if s == "total" or r["unseen"] == int(s == "unseen")]
        if sub:
            table.append(
                {
                    "support": s,
                    "n": len(sub),
                    **{k: sum(r[k] for r in sub) for k in FIELDS},
                }
            )
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "kind": kind,
            "first": first,
            "code": digest(Path(__file__)),
            "source": digest(grade / "protocol.json"),
            "reader": digest(Path(__file__).with_name("replay_t2_sources.py")),
        },
    )
    record_json(out / "details.json", rows)
    write(out / "summary.csv", table)
    print("complete", n, len(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("joint", "serial", "slots"))
    for k in ("pred", "grade", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
