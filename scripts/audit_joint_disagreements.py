"""Explain paired wins and losses from archived frozen correspondences, with no refitting."""

import argparse
import hashlib
from pathlib import Path

from predict_stitch_program import digest, read, record_json
from score_given_incidence import key
from summarize_visual_archive import rows
from summarize_visual_mates import write

from sewable.gen.stitch_program import expand

P = "visual_program"
E = "equal"
ENDPOINTS = ("stable_cut", "t2")


def classify(op, rule):
    if key(op) != key(rule):
        raise ValueError("Incorrect link")
    if op[0] == "seam_equal":
        return "plain" if rule[0] == "seam_equal" else "false_" + rule[0]
    if op[0] != rule[0]:
        return "missed_" + op[0]
    if op[1] != rule[1]:
        return "reversed_" + op[0]
    return "aligned_" + op[0]


def inspect(raw, prop, base, solved, scores):
    oracle = base["trace"]["oracle"]
    proposed = {key(o): o for o in expand(raw["geometry"], prop[P])}
    if len(oracle) != scores[P]["matched"] or scores[E]["matched"] != len(oracle):
        raise ValueError("Matched denominator changed")
    groups = [classify(op, proposed[key(op)]) for op in oracle]
    failures = {}
    for arm in (E, P):
        item = solved["trace"][arm]
        failures[arm] = set(item["bad"])
        if len(failures[arm]) != scores[arm]["over"] or not failures[arm] <= set(
            range(len(oracle))
        ):
            raise ValueError("Incorrect failed indices")
    return groups, failures


def run(old, new, replay, out, pilot):
    cfg = read(replay / "protocol.json")
    raw = read(new / "draw/predictions.json")
    prop = read(new / "rules/rules.json")
    if (
        cfg["inputs"] != [digest(x / "rules/protocol.json") for x in (old, new)]
        or cfg["old"] != digest(old / "shape/protocol.json")
        or digest(new / "rules/rules.json")
        != read(new / "rules/protocol.json")["rules"]
        or digest(new / "draw/protocol.json")
        != read(new / "rules/protocol.json")["drawing"]
        or digest(new / "draw/predictions.json")
        != read(new / "draw/protocol.json")["predictions"]
        or len(raw) != 500
        or len(prop) != 500
    ):
        raise ValueError("Changed study")
    subset = "pilot" if pilot else "full"
    n = 8 if pilot else 500
    contrasts = rows(replay / subset / "contrasts.csv")
    details = []
    hashes = hashlib.sha256()
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        path = replay / name
        hashes.update(bytes.fromhex(digest(path)))
        item = read(path)
        if not item["rank"] == raw[i - 1]["rank"] == prop[i - 1]["rank"] == i:
            raise ValueError("Changed design")
        scores = item["conditional"]
        if all(scores[P][k] == scores[E][k] for k in ENDPOINTS):
            continue
        a = item["audit"]
        if a["outcome"] == "shared":
            if (
                item["hashes"] != [digest(old / k / name) for k in ("score", "shape")]
                or item["rerank"] != scores
            ):
                raise ValueError("Invalid reuse")
            base = read(old / "old" / name)
            solved = read(old / "score" / name)
            if solved["hashes"][0] != digest(old / "old" / name):
                raise ValueError("Stale baseline")
        else:
            base, solved = a["base"], a["solved"]
        if not all(scores[k]["valid"] for k in (E, P)):
            raise ValueError("Inspect unmatched failures separately")
        groups, bad = inspect(raw[i - 1], prop[i - 1], base, solved, scores)
        for metric in ENDPOINTS:
            if scores[P][metric] == scores[E][metric]:
                continue
            win, loss = (P, E) if scores[P][metric] else (E, P)
            net = bad[loss] - bad[win]
            row = {
                "metric": metric,
                "winner": win,
                "rank": i,
                "complete": scores[P]["complete"],
                "unseen": item["unseen"],
                "contains_gather": int(
                    any(op[0] == "gather" for op in base["trace"]["oracle"])
                ),
                "contains_ease": int(
                    any(op[0] == "ease" for op in base["trace"]["oracle"])
                ),
                "loser_cut": scores[loss]["t1_fail"],
                "loser_over": len(bad[loss]),
                "only_loser_bad": len(net),
                "only_winner_bad": len(bad[win] - bad[loss]),
                "no_only_loser_bad": int(not net),
            }
            for category in (
                "plain",
                "false_gather",
                "false_ease",
                "missed_ease",
                "missed_gather",
                "reversed_ease",
                "reversed_gather",
                "aligned_ease",
                "aligned_gather",
            ):
                count = sum(groups[j] == category for j in net)
                row[category + "_seams"] = count
                row[category + "_designs"] = int(count > 0)
            if sum(v for k, v in row.items() if k.endswith("_seams")) != len(net):
                raise ValueError("Incomplete category accounting")
            details.append(row)
    result = []
    for metric in ENDPOINTS:
        (c,) = [
            r
            for r in contrasts
            if (r["support"], r["method"], r["control"], r["baseline"], r["metric"])
            == ("total", P, "conditional", E, metric)
        ]
        for winner, k in ((P, "higher"), (E, "lower")):
            group = [
                x for x in details if x["metric"] == metric and x["winner"] == winner
            ]
            if len(group) != int(c[k]) or int(c["n"]) != n:
                raise ValueError("Wrong paired contrast")
            if group:
                result.append(
                    {
                        "metric": metric,
                        "winner": winner,
                        "n": len(group),
                        **{
                            v: sum(x[v] for x in group)
                            for v in group[0]
                            if v not in ("metric", "winner", "rank")
                        },
                    }
                )
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "replay": digest(replay / "protocol.json"),
            "contrasts": digest(replay / subset / "contrasts.csv"),
            "cases": hashes.hexdigest(),
            "n": n,
        },
    )
    if details:
        write(out / "details.csv", details)
        write(out / "summary.csv", result)
    print("paired", n, len(details))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "new", "replay", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
