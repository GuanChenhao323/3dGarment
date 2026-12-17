"""Cross-check paired execution against the fixed controls and attribute each joint reversal."""

import argparse
import csv
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from verify_typed_transfer import CONTROL, NEW, OLD


def summarize(treatment, control):
    # The three checks may fail simultaneously. Count disjoint masks on the losing side.
    fail = {
        k: 0
        for k in (
            "reference",
            "instruction",
            "both",
            "own",
            "reference_own",
            "instruction_own",
            "all_three",
        )
    }
    for a, b in zip(treatment, control, strict=True):
        for row in (a, b):
            if row["joint"] != row["verified"] * row["full_rule"] * row[
                "self_pass"
            ] or not (
                row["joint"] <= row["verified"] <= row["strict"] <= row["complete"]
            ):
                raise ValueError("Invalid joint decision")
        if a["joint"] and not b["joint"]:
            mask = sum(
                (1 - b[k]) << i
                for i, k in enumerate(("verified", "full_rule", "self_pass"))
            )
            fail[tuple(fail)[mask - 1]] += 1
    return fail


def aggregate(rows):
    table = []
    for group in ("all", "unseen"):
        subset = [r for r in rows if group in r["tags"]]
        if not subset:
            continue
        for k in ("mode", "shuffled", *OLD):
            a = [r["scores"]["typed"] for r in subset]
            b = [r["scores"][k] for r in subset]
            gains = summarize(a, b)
            losses = summarize(b, a)
            if sum(gains.values()) - sum(losses.values()) != sum(
                x["joint"] - y["joint"] for x, y in zip(a, b, strict=True)
            ):
                raise ValueError("Incomplete reversal count")
            for direction, part in (("gain", gains), ("loss", losses)):
                table.append(
                    {
                        "support": group,
                        "control": k,
                        "direction": direction,
                        "n": len(a),
                        "same_rules": sum(r["identical"][k] for r in subset),
                        "discordant": sum(part.values()),
                        **part,
                    }
                )
    return table


def run(root, first, published):
    private(root)
    part = "first" if first else "all"
    m, files = inputs(root / "typed_verify", part, "verify_typed_transfer")
    if m["sources"]["neutral_grade"] != CONTROL or any(
        digest(root / k / "all/done.json") != v for k, v in m["sources"].items()
    ):
        raise ValueError("Changed archives")
    sources = {
        k: inputs(root / k, "all", s)[1]
        for k, s in (
            ("neutral_grade", "grade_neutral_joint"),
            ("typed_transfer", "transfer_typed_links"),
            ("neutral_joint", "project_neutral_joint"),
        )
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        v = checked(root / "typed_verify", files, i)
        if any(
            v["input"][k] != idx[f"case_{i:03d}.json"] for k, idx in sources.items()
        ):
            raise ValueError("Mixed designs")
        old, pred, ctrl = [checked(root / k, idx, i) for k, idx in sources.items()]
        if (
            v["tags"] != old["tags"]
            or v["exact"] != old["exact"]
            or any(v["scores"][k] != old["scores"][k] for k in OLD)
        ):
            raise ValueError("Archived control changed")
        rules = {**ctrl.get("rules", {}), **pred.get("rules", {})}
        identical = {}
        for k in (*NEW, *OLD):
            if k == "typed":
                continue
            same = rules.get(k) == rules.get("typed")
            identical[k] = int(same)
            if same and v["scores"]["typed"] != v["scores"][k]:
                raise ValueError("Same request changed outcome")
        rows.append({**v, "identical": identical})
    table = aggregate(rows)
    if not first:
        with (root / "typed_verify/all/typed_transfer_pairs.csv").open(newline="") as f:
            pairs = {
                (r["support"], r["control"]): r
                for r in csv.DictReader(f)
                if r["metric"] == "joint"
            }
        for r in table:
            t = pairs[r["support"], r["control"]]
            field = "higher" if r["direction"] == "gain" else "lower"
            if int(t[field]) != r["discordant"] or int(t["n"]) != r["n"]:
                raise ValueError("Wrong paired totals")
    if published:
        if render(table) != Path("reports/typed_transfer_reversals.csv").read_bytes():
            raise ValueError("Changed published reversals")
        print("Verified joint reversals")
    else:
        print(render(table).decode(), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
