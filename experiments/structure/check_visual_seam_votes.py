"""Rebuild the matched-seam confusion table and verify archived aggregate results."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_ordered_instructions import annotated, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read
from score_rule_recovery import pair

from experiments.structure import check_position_archives as positions
from experiments.structure import grade_visual_seam_votes as g
from sewable.gen.stitch_program import expand

FULL = "e0a05c3522abb62b48a8e23d753cdac9ce7a194121c516ca3cddf1f6f6143db8"
s = g.sp
KINDS = ("seam_equal", "ease", "gather")
FIELDS = ("target", "match", "pred", "kind", "side", "three", "gain", "loss", "changed")


def correctness(obj, rules, target, links):
    if len(rules) != len(links):
        raise ValueError("Lost command")
    results = {}
    for cmd, (a, b, _), link in zip(rules, obj["stitches"], links, strict=True):
        if link["source"] == "unmatched":
            continue
        u, v = link["gt"]
        k = pair(u, v)
        kind, donor, t, length = target[k]
        if link["source"] != "gt_match" or kind != link["type"] or k in results:
            raise ValueError("Invalid truth")
        if kind == "seam_equal":
            ok = not cmd
        else:
            ok = bool(
                cmd
                and cmd[0] == kind
                and tuple((u, v)[cmd[1]]) == donor
                and abs(cmd[2] - t) * length / (int(kind == "ease") + t) <= 3
            )
        results[k] = (int(ok), cmd)
    return results


def check(features, root, paired, refs):
    src = s.sources(features, root, paired)
    solved = s.verify(root / s.STUDY, g.DRAW)
    grade = s.verify(root / g.STUDY, FULL)
    if g.protocol(features, paired, refs) != read(
        grade[0] / "protocol.json"
    ) or s.protocol(features, paired) != read(solved[0] / "protocol.json"):
        raise ValueError("Protocol drift")
    truth = g.cohort(paired, refs)
    counts = {
        (t, m, k): Counter()
        for t in ("all", "complete", "partial")
        for m in s.METHODS
        for k in ("all", *KINDS)
    }
    rows = []
    for i, ref in enumerate(truth, 1):
        key = f"case_{i:03d}.json"
        head, entry, codes, proof, plan = s.case(src, i)
        draw = checked(*solved, i)
        row = checked(*grade, i)
        if not (
            row["input"] == solved[1][key]
            and proof == draw["input"]
            and head == row["head"] == draw["head"]
            and row["rank"] == i
            and row["fresh"] == len(draw["fresh"])
        ):
            raise ValueError("Unpaired inputs")
        rows.append(row)
        s.resolve(entry, codes, draw)
        scores = row["scores"]
        if row["source"] != digest(grade[0] / "protocol.json") or draw[
            "source"
        ] != digest(solved[0] / "protocol.json"):
            raise ValueError("Changed signature")
        obj = entry["drawing"]["geometry"]
        links = row["proof"]["initial"]["correspondence"]
        target = g.old.expected(*g.old.reference(ref))
        gold = g.old.structure(json.loads(ref["geometry_text"]))
        exact = int(
            g.old.contour_key(*g.old.structure(obj)) == g.old.contour_key(*gold)
        )
        annotated_gold = annotated(gold, truth=target)
        ordered, whole = rings(annotated_gold, True), rings(annotated_gold, False)
        start = correctness(obj, codes["program"], target, links)
        for m, rules in codes.items():
            positions.check({**scores, "program": scores[m]}, exact)
            op = expand(obj, rules)
            match = g.old.score(target, obj["stitches"], op, links)
            success = correctness(obj, rules, target, links)
            cyclic = g.cyclic(named(plan["partners"]), rules, ordered, whole)
            z = scores[m]
            if (
                any(cyclic[k] != z[k] for k in cyclic)
                or sum(x[0] for x in success.values()) != z["hits"]
                or match["all"]["full_rule"] != z["full_rule"]
                or match["all"]["complete"] != scores["raw"]["complete"]
            ):
                raise ValueError("Recomputed rule drift")
            tag = "complete" if match["all"]["complete"] else "partial"
            for cohort in ("all", tag):
                for kind in ("all", *KINDS):
                    c = counts[cohort, m, kind]
                    c.update(match[kind])
                    c["designs"] += 1
                for k, (hit, cmd) in success.items():
                    for kind in ("all", target[k][0]):
                        c = counts[cohort, m, kind]
                        c["gain"] += int(hit and not start[k][0])
                        c["loss"] += int(not hit and start[k][0])
                        c["changed"] += int(cmd != start[k][1])
    for name, table in g.tables(rows).items():
        blob = render(table)
        if (
            blob != (grade[0] / "all" / name).read_bytes()
            or blob != Path("reports", name).read_bytes()
        ):
            raise ValueError("Aggregate drift")
    return [
        {
            "set": t,
            "method": m,
            "role": k,
            "n": v["designs"],
            **{f: v[f] for f in FIELDS},
        }
        for (t, m, k), v in counts.items()
    ]


def run(features, root, paired, refs, published):
    private(root)
    blob = render(check(features, root, paired, refs))
    if published:
        if blob != Path("reports/visual_vote_seams.csv").read_bytes():
            raise ValueError("Wrong seam table")
        print("500 verified", FULL)
    else:
        print(blob.decode("ascii"), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
