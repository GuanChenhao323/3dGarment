"""Recompute role and number recovery before projection from the sealed command lists."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_role_support import ARMS, DRAWS, METHODS
from paired8_transfer import load_sources, private, reference
from paired_program_peers import archive
from predict_stitch_program import digest
from project_agreed_values import get
from project_role_support import PLAN, combine
from score_rule_recovery import expected, score
from seam_fragments import signature

FIELDS = ("n", "match", "side", "exact", "three", "complete", "full_exact", "full_rule")


def tables(rows):
    results = []
    for m in METHODS:
        total = {k: sum(r["counts"][m][k] for r in rows) for k in FIELDS}
        if (
            len(rows) != 500
            or total["n"] != 14266
            or total["match"] != 7632
            or total["complete"] != 126
        ):
            raise ValueError("Wrong denominator")
        results.append({"method": m, "designs": len(rows), **total})
    return {"role_support_instructions.csv": results}


def run(val, adr, refs, root, first, published):
    private(root)
    out = root / "audit_role_support"
    pred = root / "role_support"
    hashes, source, _, _, texts, truth = load_sources(val, adr, refs)
    if digest(pred / "all/done.json") != DRAWS:
        raise ValueError("Prediction drift")
    _, index = inputs(pred, "all", "project_role_support")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "inputs": hashes,
        "draws": DRAWS,
        "refs": digest(refs),
        "helpers": signature(
            (
                "paired8_transfer",
                "project_agreed_values",
                "grade_role_support",
                "project_role_support",
                "score_rule_recovery",
                "paired_program_peers",
            )
        ),
    }

    def one(i, name):
        d, g, sig = source(i)
        rec = checked(pred, index, i)
        if sig["draw8"] != rec["input"]:
            raise ValueError("Unpaired input")
        item = d["drawings"]["program"]
        labels = expected(*reference(truth[i - 1]))
        if "invalid" in item:
            ops = {m: [] for m in METHODS}
            stitches = []
            links = []
        else:
            links = g["proof"]["program"]["initial"]
            stitches = json.loads(texts["program"][i - 1])["stitches"]
            ops = {
                m: get(item, k)["operations"]
                for m, k in (("P", "procedure"), ("E", "emitted"))
            }
            for m, arm in ARMS.items():
                ops[m] = combine(ops["P"], ops["E"], rec["changes"][arm])
                owner = rec["use"][arm]
                solved = (
                    rec["solutions"][owner]
                    if owner in ARMS.values()
                    else get(item, owner)
                )
                if ops[m] != solved["operations"]:
                    raise ValueError("Operation drift")
        counts = {}
        for m in METHODS:
            v = score(labels, stitches, ops[m], links)["all"]
            counts[m] = {k: len(labels) if k == "n" else v.get(k, 0) for k in FIELDS}
            if m in ("E", "P"):
                ref = g["results"][
                    "program_" + ("emitted" if m == "E" else "procedure")
                ]
                for a, b in (
                    ("three", "correct"),
                    ("match", "matched"),
                    ("full_rule", "full_rule"),
                    ("complete", "complete"),
                    ("side", "side"),
                ):
                    if counts[m][a] != ref[b]:
                        raise ValueError("Control drift")
        return {"input": index[name], "counts": counts}

    if published:
        old, idx = inputs(out, "all", Path(__file__).stem)
        if stamp != old:
            raise ValueError("Protocol drift")
        rows = [checked(out, idx, i) for i in range(1, 501)]
        for k, table in tables(rows).items():
            if any(
                p.read_bytes() != render(table)
                for p in (out / "all" / k, Path("reports", k))
            ):
                raise ValueError("Public table drift")
    else:
        archive(out, stamp, first, one, tables)
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))
