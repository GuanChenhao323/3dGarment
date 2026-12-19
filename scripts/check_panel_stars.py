"""Verify panel coverage from counts of matched ends, independent of seam-set ordering."""

import argparse
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

from audit_panel_stars import ARMS, SOURCES, SPEC, STAGES, tables
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from repeat_typed_grade import ALL
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference


def complete(target, stitches, links):
    # Count both ends of a self stitch here. Each endpoint must match once.
    wanted = {tuple(e) for pair in target for e in pair}
    needed = Counter(p for p, _ in wanted)
    supplied = Counter(p for a, b, _ in stitches for p, _ in (a, b))
    pairs = Counter()
    seen = set()
    for (a, b, _), r in zip(stitches, links, strict=True):
        if r["source"] == "unmatched":
            continue
        if r["source"] != "gt_match":
            raise ValueError("Unexpected declaration")
        for src, dst in zip((a, b), r["gt"], strict=True):
            if tuple(dst) not in wanted or tuple(dst) in seen:
                raise ValueError("Invalid or repeated reference endpoint")
            seen.add(tuple(dst))
            pairs[src[0], dst[0]] += 1
    return {dst for (src, dst), n in pairs.items() if n == needed[dst] == supplied[src]}


def run(root, paired, refs, first):
    private(root)
    out = root / "panel_stars_v2"
    part = "first" if first else "all"
    meta, files = inputs(out, part, "audit_panel_stars")
    src = {k: inputs(root / k, "all", v)[1] for k, v in SOURCES.items()}
    if not (
        meta["plan"] == digest(SPEC)
        and meta["code"] == digest(Path("scripts/audit_panel_stars.py"))
        and meta["paired"] == digest(paired / "paired.json")
        and meta["refs"] == digest(refs)
        and meta["inputs"] == {k: digest(root / k / "all/done.json") for k in src}
    ):
        raise ValueError("Changed inputs")
    truth = cohort(paired, refs)
    rows = []
    count = 0
    for i in PILOT if first else range(1, 501):
        row = checked(out, files, i)
        name = f"case_{i:03d}.json"
        if row["input"] != {k: v[name] for k, v in src.items()}:
            raise ValueError("Mismatched case")
        d = checked(root / "forest_patterns", src["forest_patterns"], i)
        o = checked(root / "forest_verification", src["forest_verification"], i)
        target = expected(*reference(truth[i - 1]))
        panels = defaultdict(set)
        for pair, (kind, *_) in target.items():
            for p, _ in pair:
                panels[p].add(kind)
        directed = {p for p, kinds in panels.items() if kinds - {"seam_equal"}}
        if set(row["panels"]) != set(panels) or set(row["directed"]) != directed:
            raise ValueError("Denominator drift")
        reconstructed = {}
        for s in ALL:
            for reader in ARMS:
                k = "original" if reader == "joint" else reader
                j = d["runs"][s][k]
                u = d["entries"][j]["draft"]
                if u not in reconstructed:
                    stitches = d["drawings"][u]["geometry"]["stitches"]
                    links = o["proofs"][u]["initial"]["correspondence"]
                    reconstructed[u] = complete(target, stitches, links)
                    count += 1
                scores = row["results"][s][reader]
                if reconstructed[u] != set(scores["initial"]):
                    raise ValueError("Independent end counts disagree")
                for left, right in pairwise(STAGES[:6]):
                    if not set(scores[right]) <= set(scores[left]):
                        raise ValueError("Inconsistent panel checks")
                if (
                    not set(scores["passed"])
                    <= set(scores["geometry"])
                    <= set(scores["stable"])
                ):
                    raise ValueError("Invalid length check")
        rows.append(row)
    data = tables(rows, first)
    for k, values in data.items():
        raw = render(values)
        if (
            raw != (out / part / k).read_bytes()
            or not first
            and raw != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed public table")
    print(
        "checked",
        len(rows),
        "designs",
        count,
        "distinct drafts within designs",
        digest(out / part / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
