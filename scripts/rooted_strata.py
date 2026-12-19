"""Attribute full-program recovery and per-stitch gains on sealed predictions."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_rooted_reader import LEVELS
from grade_rooted_reader import MODES, PRED
from paired8_transfer import load_sources, private, reference
from paired_program_peers import archive
from predict_stitch_program import digest
from project_agreed_values import get
from project_stitch_addresses import ARMS
from score_rule_recovery import agreement, expected
from seam_fragments import signature
from verify_rooted_reader import ROLES

PLAN = Path("docs/rooted-strata.md")


def tally(text, item, proof, labels, reader, grades):
    slots = Counter()
    joins = []
    if reader is not None:
        ops = {
            "named": get(item, "procedure")["operations"],
            **{m: reader[m]["ops"] for m in ("root", "words")},
        }
        by_key = {m: {pair(*op[1:3]): op for op in col} for m, col in ops.items()}
        for (a, b, _), link, level, tied in zip(
            json.loads(text)["stitches"],
            proof["initial"],
            reader["root"]["levels"],
            reader["tied"],
            strict=True,
        ):
            k = pair(a, b)
            key = "tie" if tied else level
            slots[key] += 1
            if not link["gt"]:
                continue
            x, y = link["gt"]
            kind, donor, value, length = labels[pair(x, y)]
            direction = tuple(a if tuple(x) == donor else b)
            u = {"level": key, "changed": by_key["named"][k] != by_key["root"][k]}
            for m in MODES:
                hits = agreement(kind, value, length, by_key[m][k], direction)
                for f in ("side", "three"):
                    u[m + "_" + f] = int(hits.get(f, 0))
            joins.append(u)
    for m in MODES:
        if len(joins) != grades[m]["all"]["match"] or any(
            sum(t[m + "_" + f] for t in joins) != grades[m]["all"][f]
            for f in ("side", "three")
        ):
            raise ValueError("Missed score")
    n = len(labels)
    return {
        "size": n,
        "complete": len(joins) == n == sum(slots.values()) > 0,
        "familiar": slots["component"] == sum(slots.values()) > 0,
        "ease": bool(grades["root"]["ease"]["target"]),
        "nonmodal": bool(grades["root"]["other_gather"]["target"]),
        "joins": joins,
        **{m: grades[m]["all"]["full_rule"] for m in MODES},
    }


def groups(rows):
    matched = [r for r in rows if r["complete"]]
    cut = median(r["size"] for r in matched)
    yield "all", rows
    yield "incomplete", [r for r in rows if not r["complete"]]
    yield "complete", matched
    yield "at_most_median", [r for r in matched if r["size"] <= cut]
    yield "above_median", [r for r in matched if r["size"] > cut]
    for k in ("familiar", "ease", "nonmodal"):
        for flag in (False, True):
            yield ("" if flag else "no_") + k, [r for r in matched if r[k] == flag]


def tables(rows):
    designs = []
    levels = []
    for arm in ARMS:
        g = [r[arm] for r in rows]
        mid = median(r["size"] for r in g if r["complete"])
        for k, sub in groups(g):
            for m in ("words", "named"):
                designs.append(
                    {
                        "arm": arm,
                        "subset": k,
                        "control": m,
                        "n": len(sub),
                        "cut": mid,
                        "root": sum(r["root"] for r in sub),
                        "baseline": sum(r[m] for r in sub),
                        "gain": sum(r["root"] and not r[m] for r in sub),
                        "loss": sum(r[m] and not r["root"] for r in sub),
                    }
                )
        for level in ("all", *LEVELS, "tie"):
            joins = [
                t
                for r in g
                for t in r["joins"]
                if level == "all" or t["level"] == level
            ]
            for m in ("words", "named"):
                for f in ("side", "three"):
                    a = "root_" + f
                    b = m + "_" + f
                    levels.append(
                        {
                            "arm": arm,
                            "level": level,
                            "control": m,
                            "metric": f,
                            "n": len(joins),
                            "different_from_named": sum(t["changed"] for t in joins),
                            "root": sum(t[a] for t in joins),
                            "baseline": sum(t[b] for t in joins),
                            "gain": sum(t[a] and not t[b] for t in joins),
                            "loss": sum(t[b] and not t[a] for t in joins),
                        }
                    )
    return {"rooted_strata.csv": designs, "rooted_switches.csv": levels}


def run(val, adr, refs, root, first, published):
    private(root)
    out = root / "rooted_strata"
    hashes, source, _, _, texts, truth = load_sources(val, adr, refs)
    studies = (
        ("rooted_predictions", "predict_rooted_reader", PRED),
        ("rooted_grade", "grade_rooted_reader", ROLES),
    )
    sources = []
    for folder, script, h in studies:
        path = root / folder
        if digest(path / "all/done.json") != h:
            raise ValueError("Archive drift")
        sources.append((path, inputs(path, "all", script)[1]))
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "inputs": hashes,
        "refs": digest(refs),
        "archives": [s[2] for s in studies],
        "helpers": signature(
            (
                "paired8_transfer",
                "paired_program_peers",
                "project_agreed_values",
                "score_rule_recovery",
                "score_stitch_program",
                "verify_rooted_reader",
            )
        ),
    }

    def one(i, name):
        d, g, sig = source(i)
        pred, roles = [checked(folder, index, i) for folder, index in sources]
        ids = [index[name] for _, index in sources]
        if roles["input"][:2] != [ids[0], sig] or pred["input"] != sig["draw8"]:
            raise ValueError("Unpaired predictions")
        labels = expected(*reference(truth[i - 1]))
        return {
            "input": ids,
            **{
                k: tally(
                    texts[k][i - 1],
                    d["drawings"][k],
                    g["proof"][k],
                    labels,
                    pred["readers"][k],
                    roles[k],
                )
                for k in ARMS
            },
        }

    if published:
        old, index = inputs(out, "all", Path(__file__).stem)
        if stamp != old:
            raise ValueError("Protocol drift")
        rows = [checked(out, index, i) for i in range(1, 501)]
        for k, table in tables(rows).items():
            if any(
                p.read_bytes() != render(table)
                for p in (out / "all" / k, Path("reports", k))
            ):
                raise ValueError("Public table drift")
    else:
        archive(out, stamp, first, one, tables)
    path = out / ("first" if first else "all")
    for p in sorted(path.glob("*.csv")):
        print(p.name, digest(p))
    print(digest(path / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
