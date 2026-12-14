"""Stratify paired target readouts by independent harvest flags. No new solves."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature


def trace(ref, lineage, case):
    gt, graph = reference(ref)
    labels = expected(gt, graph)
    flags = {s["decoded_index"]: s for s in lineage["seams"]}
    if set(flags) != set(range(len(gt.stitches))) or len(flags) != len(
        lineage["seams"]
    ):
        raise ValueError("Missing source address")
    proof = case["proof"]["target"]
    data = proof["methods"]
    rows = case["rows"]["target"]
    links = proof["initial"]
    records = []
    for method in ("typed", "measured"):
        ops = {pair(*op[1:3]): op for op in data[method]["ops"]}
        hits = 0
        for j, (stitch, link) in enumerate(zip(gt.stitches, links, strict=True)):
            a, b = stitch.a, stitch.b
            if (
                link["stitch"] != j
                or tuple(map(tuple, link["gt"])) != (a, b)
                or link["source"] != "gt_match"
            ):
                raise ValueError("Nonidentity calibration")
            key = pair(a, b)
            kind, donor, value, length = labels[key]
            item = flags[j]
            if kind != item["rule"]:
                raise ValueError("Mismatched harvest")
            metrics = agreement(kind, value, length, ops[key], donor)
            if method == "typed" and not metrics.get("side"):
                raise ValueError("Role mismatch")
            fail = int(not metrics.get("three"))
            hits += 1 - fail
            records.append(
                {
                    "method": method,
                    "rule": kind,
                    "flag": item["class"],
                    "fail": fail,
                    "over": item["masks"][0][-1],
                    "spec_over": item["masks"][0][0],
                }
            )
        if hits != rows[method]["correct"]:
            raise ValueError("Changed score")
    return {
        "records": records,
        "rows": {
            m: {k: v[k] for k in ("verified", "joint", "t2", "full_rule")}
            for m, v in rows.items()
        },
        "flagged": int(any(v["class"] != "unflagged" for v in flags.values())),
        "flagged_over": int(
            any(v["class"] != "unflagged" and v["masks"][0][-1] for v in flags.values())
        ),
        "raw_over": int(any(v["masks"][0][-1] for v in flags.values())),
    }


def tables(group):
    cases = []
    seams = []
    for flag in ("all", "flagged", "flagged_over", "raw_over"):
        for state in (1,) if flag == "all" else (0, 1):
            subset = [r for r in group if flag == "all" or r[flag] == state]
            for m in ("measured", "typed", "read_gather", "read_ease"):
                for k in ("verified", "joint", "t2", "full_rule"):
                    diffs = [r["rows"]["original"][k] - r["rows"][m][k] for r in subset]
                    cases.append(
                        {
                            "support": flag,
                            "condition": state,
                            "n": len(subset),
                            "control": m,
                            "metric": k,
                            "original": sum(r["rows"]["original"][k] for r in subset),
                            "baseline": sum(r["rows"][m][k] for r in subset),
                            "gain": diffs.count(1),
                            "loss": diffs.count(-1),
                        }
                    )
    for m in ("typed", "measured"):
        for rule in ("gather", "ease", "seam_equal"):
            for flag in ("unflagged", "mismatch", "uncertain"):
                subset = [
                    s
                    for r in group
                    for s in r["records"]
                    if (s["method"], s["rule"], s["flag"]) == (m, rule, flag)
                ]
                seams.append(
                    {
                        "method": m,
                        "rule": rule,
                        "flag": flag,
                        "n": len(subset),
                        "miss": sum(s["fail"] for s in subset),
                        "miss_spec_over": sum(
                            s["fail"] * s["spec_over"] for s in subset
                        ),
                        "miss_decoded_over": sum(s["fail"] * s["over"] for s in subset),
                    }
                )
    return {"strata.csv": cases, "seams.csv": seams}


def run(paired, refs, source, target, out, first):
    meta, files = inputs(source, "all", "trace_native_declarations")
    m = read(target / "protocol.json")
    done = read(target / "all.json")
    stamp = digest(target / "protocol.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["paired"] != digest(paired / "paired.json")
        or m["source"] != digest(paired / "program.val.jsonl")
        or not m["refs"] == meta["refs"] == digest(refs)
        or m["helpers"] != signature(m["helpers"])
        or done["protocol"] != stamp
    ):
        raise ValueError("Changed cohort")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "trace": digest(source / "all/done.json"),
            "target": digest(target / "all.json"),
            "helpers": signature(
                ("score_rule_recovery", "score_stitch_program", "score_coupled_images")
            ),
        },
    )
    key = digest(out / "protocol.json")
    pilot = read(out / "first/done.json") if not first else None
    saved = {}
    group = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        name = f"case_{i:03d}.json"
        f = target / f"case_{i:04d}.json"
        row = read(f)
        if (
            digest(f) != done["files"][f.name]
            or row["rank"] != i
            or row["design"] != ref["design_id"]
            or row["protocol"] != stamp
        ):
            raise ValueError("Changed target")
        prior = checked(source, files, i)
        if pilot and i <= 8:
            r = checked(out, pilot["files"], i)
        else:
            r = dict(rank=i, source=key, **trace(ref, prior, row))
            record_json(out / name, r)
        saved[name] = digest(out / name)
        group.append(r)
    finish(out, "first" if first else "all", saved, tables(group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("paired", "refs", "source", "target", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--first", action="store_true")
    run(**vars(parser.parse_args()))
