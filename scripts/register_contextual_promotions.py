"""Register all geometry-selected promotions and score their marginal effect on a frozen generator."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from calibrate_seam_residuals import lengths, relations
from compare_visible_repairs import length_relation
from evaluate_contextual_seam_lengths import grade, selected_rows
from prepare_recovered_drapes import record_json
from trace_sparse_repairs import by_id


def register(a):
    roster = json.loads(a.roster.read_text())["ids"]
    if len(set(roster)) != len(roster):
        raise ValueError("Duplicate source design")
    inputs = selected_rows(a.records, None, set(roster))
    changes = json.loads(a.evidence.read_text())
    if changes["policy"] not in (
        "masked-length-ease-to-gather-v1",
        "both-edge-agreement-v1",
        "unanimous-construction-v1",
        "anonymous-other-layouts-v1",
    ):
        raise ValueError("Unexpected proposal protocol")
    selected = defaultdict(list)
    for change in changes["changes"]:
        gid = change["id"]
        sides = tuple(map(tuple, change["edges"]))
        raw = length_relation(*map(list, sides), *lengths(inputs[gid])[sides])
        before, after = change["before"], change["after"]
        if raw != before or before[0] != "ease" or after[0] != "gather":
            raise ValueError("Geometry proposal differs from the supplied view")
        if before[1:3] == after[1:3]:
            if any(x["edges"] == change["edges"] for x in selected[gid]):
                raise ValueError("Duplicate proposal")
            selected[gid].append(change)
    ids = [gid for gid in roster if gid in selected]
    content = "".join(
        json.dumps(inputs[gid], ensure_ascii=False) + "\n" for gid in ids
    ).encode()
    dest = a.out / "records.jsonl"
    if dest.exists() and dest.read_bytes() != content:
        raise ValueError(
            "Stored generator inputs differ from the registered candidates"
        )
    if not dest.exists():
        dest.write_bytes(content)
    record_json(
        a.out / "protocol.json",
        {
            "population": len(roster),
            "candidates": ids,
            "seams": sum(map(len, selected.values())),
            "proposals": dict(selected),
            "records_sha256": hashlib.sha256(content).hexdigest(),
            "evidence_sha256": hashlib.sha256(a.evidence.read_bytes()).hexdigest(),
            "roster_sha256": hashlib.sha256(a.roster.read_bytes()).hexdigest(),
        },
    )


def score(a):
    p = json.loads((a.out / "protocol.json").read_text())
    records = a.out / "records.jsonl"
    if hashlib.sha256(records.read_bytes()).hexdigest() != p["records_sha256"]:
        raise ValueError("Registered records changed")
    rows = by_id(records)
    predictions = by_id(a.raw) if rows else {}
    if rows and getattr(a, "superset", None):
        parent = json.loads((a.superset / "protocol.json").read_text())
        source = a.superset / "records.jsonl"
        if (
            p["roster_sha256"] != parent["roster_sha256"]
            or list(predictions) != parent["candidates"]
            or hashlib.sha256(source.read_bytes()).hexdigest()
            != parent["records_sha256"]
        ):
            raise ValueError("Invalid enclosing candidate generation")
        enclosing = by_id(source)
        for gid, row in rows.items():
            if enclosing.get(gid) != row or not all(
                proposal in parent["proposals"].get(gid, [])
                for proposal in p["proposals"][gid]
            ):
                raise ValueError(
                    "Candidate or proposed substitution outside the enclosing study"
                )
        predictions = {gid: predictions[gid] for gid in rows}
    if list(rows) != p["candidates"] or list(predictions) != list(rows):
        raise ValueError("Different registered generator outputs")
    counts, trace = Counter(), []
    for gid, r in rows.items():
        true = relations(r["messages"][-1]["content"][0]["text"])
        try:
            pred = relations(predictions[gid]["text"])
        except (TypeError, ValueError, KeyError):
            pred = {}
        for ch in p["proposals"][gid]:
            k = tuple(map(tuple, ch["edges"]))
            (gt,) = true[k]
            inferred = pred.get(k, [])
            if len(inferred) != 1 or inferred[0][:3] != ch["before"][:3]:
                counts["abstained"] += 1
                continue
            before, after = inferred[0], ch["after"]
            counts["applied"] += 1
            counts["gained"] += int(grade(after, gt) and not grade(before, gt))
            counts["lost"] += int(grade(before, gt) and not grade(after, gt))
            counts["false_promotions"] += int(gt[0] != "gather")
            trace.append(
                {
                    "id": gid,
                    "edges": ch["edges"],
                    "original": before,
                    "updated": after,
                    "true": gt,
                }
            )
    record_json(
        a.out / "score.json",
        {
            "population": p["population"],
            "candidates": len(rows),
            "seams": p["seams"],
            "counts": dict(counts),
            "changes": trace,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    reg = subs.add_parser("register")
    for name in ("roster", "records", "evidence", "out"):
        reg.add_argument("--" + name, required=True, type=Path)
    sc = subs.add_parser("score")
    sc.add_argument(
        "--superset",
        type=Path,
        help="Reuse predictions for a verified enclosing candidate registry on the same roster.",
    )
    for name in ("out", "raw"):
        sc.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (register if args.action == "register" else score)(args)
