"""Audit rule prediction at fixed free-closure addresses, apart from solved seams."""

import argparse
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_contact_continuations import SIZE
from draw_port_stream import checked
from grade_contact_tables import kind
from grade_role_amount import PAIRS, subsets
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval

READERS = ("learned", "table")
METRICS = ("verified", "complete", "iou_ppm", "f1_ppm")


def reports(rows):
    """No reference edge contributes to the amount contrast without two correct donors."""
    result = []
    for support, seq in subsets(rows):
        if not seq:
            continue
        for k in ("seam_equal", "ease", "modal", "other_gather"):
            ops = [v for r in seq for v in r["ops"] if v["kind"] == k]
            for m in READERS:
                other = "table" if m == "learned" else "learned"
                errs = [v[m]["mm"] for v in ops if v["common"]]
                result.append(
                    {
                        "support": support,
                        "n": len(seq),
                        "kind": k,
                        "method": m,
                        "matched": len(ops),
                        **{
                            s: sum(v[m]["role"] == s for v in ops)
                            for s in ("none", "false_gather", "wrong_side", "correct")
                        },
                        "common": len(errs),
                        "over": sum(x > 3 for x in errs),
                        "receiver_over": sum(
                            v["common"] and v[m]["receiver_mm"] > 3 for v in ops
                        ),
                        "mae_um": round(1000 * sum(errs) / len(errs)) if errs else "",
                        "closer": sum(
                            v["common"] and v[m]["mm"] + 1e-7 < v[other]["mm"]
                            for v in ops
                        ),
                        "amount_changed": sum(
                            v["common"] and v[m]["ratio"] != v[other]["ratio"]
                            for v in ops
                        ),
                    }
                )
    return result


def contrasts(rows):
    result = []
    for g, seq in subsets(rows):
        if g not in ("all", "swapped", "other") or not seq:
            continue
        for a, b in PAIRS:
            delta = np.array(
                [
                    [
                        (r["scores"][a][k] - r["scores"][b][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in seq
                ]
            )
            for k, z, bounds in zip(METRICS, delta.T, interval(delta), strict=True):
                result.append(effect(g, a, b, k, z, bounds))
    return result


def prediction(code, donor, op, mm):
    if not code:
        return {"role": "none"}
    ratio = code[2]
    if donor is None:
        return {"role": "false_gather"}
    if code[1] != donor:
        return {"role": "wrong_side"}
    return {"role": "correct", "ratio": ratio, "mm": mm * abs(1 / ratio - 1 / op[3])}


def evidence(r, e, gt, graph):
    if not r["raw"]["post"]["valid"]:
        if r["raw"]["post"]["matched"]:
            raise ValueError("Unusable initial match")
        return []
    d = e["drafts"]["free"]["geometry"]
    tr = r["proof"]["free"]["initial"]
    truth = {pair(*t[1:3]): t for t in tr["ops"]}
    details = []
    for c in tr["correspondence"]:
        if c["gt"] is None:
            continue
        j = c["stitch"]
        a, b, _ = d["stitches"][j]
        op = truth[pair(a, b)]
        if op[0] != c["type"]:
            raise ValueError("Inconsistent transfer")
        side = int(op[1] == b) if op[0] == "gather" else None
        length = gt.edge(tuple(c["gt"][side])).length() if side is not None else None
        pred = {m: prediction(e["rules"][m][j], side, op, length) for m in READERS}
        if side is not None:
            ref = graph.seam_relation_for_stitch(*map(tuple, c["gt"]))
            if (
                ref.type != "gather"
                or tuple(ref.args["a"]) != tuple(c["gt"][side])
                or abs(ref.args["r"] - op[3]) > 1e-8
            ):
                raise ValueError("Wrong gather direction or amount")
            receiver = gt.edge(tuple(ref.args["b"])).length()
            for info in pred.values():
                if info["role"] == "correct":
                    info["receiver_mm"] = receiver * abs(info["ratio"] / op[3] - 1)
        common = all(x["role"] == "correct" for x in pred.values())
        details.append({"j": j, "kind": kind(op), "common": common, **pred})
    if len(details) != len(truth) or len(details) != r["raw"]["post"]["matched"]:
        raise ValueError("Lost initial match")
    return details


def run(paired, refs, draw, graded, out, first):
    a, b = [read(d / "all/done.json") for d in (draw, graded)]
    meta = read(graded / "protocol.json")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and meta["source"] == digest(draw / "all/done.json")
        and meta["refs"] == digest(refs)
        and meta["helpers"] == signature(meta["helpers"])
        and read(draw / "protocol.json")["paired"] == digest(paired / "paired.json")
        and b["source"] == digest(graded / "protocol.json")
        and a["source"] == digest(draw / "protocol.json")
    ):
        raise ValueError("Changed sources")
    cases = cohort(paired, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "source": digest(graded / "all/done.json"),
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_role_amount",
                    "grade_contact_tables",
                    "score_joint_runs",
                    "score_stitch_program",
                    "summarize_visual_mates",
                    "audit_metric_evidence",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Changed pilot")
    for i in range(SIZE + 1, 1 + (SIZE + 8 if first else 500)):
        name = f"case_{i:03d}.json"
        r = checked(graded, b["files"], i)
        d = checked(draw, a["files"], i)
        ref = cases[i - 1]
        if r["design"] != ref["design_id"] or r["input"] != a["files"][name]:
            raise ValueError("Different reference")
        if not first and i <= SIZE + 8:
            v = checked(out, pilot["files"], i)
            if v["input"] != b["files"][name]:
                raise ValueError("Wrong pilot row")
        else:
            gt, graph = reference(ref)
            v = {
                "source": stamp,
                "rank": i,
                "input": b["files"][name],
                "ops": evidence(r, d["entry"], gt, graph),
            }
            record_json(out / name, v)
        files[name] = digest(out / name)
        rows.append(
            {
                **{k: r[k] for k in ("support", "gathers", "counts", "scores")},
                "ops": v["ops"],
            }
        )
    finish(
        out,
        "first" if first else "all",
        files,
        {"roles.csv": reports(rows), "intervals.csv": contrasts(rows)},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "graded", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
