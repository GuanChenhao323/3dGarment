"""Check complete geometric assignment witnesses for one-sided 8B matches."""

import argparse
import json
from pathlib import Path

import paired_fidelity as fidelity
from audit_edge_assignment import classify
from audit_sewn_order import levels
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from edge_assignment_gap import inspect
from match_witness import EPS
from paired_endpoint import locked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import discordant_contacts as src
from sewable.gen.stitch_program import compact

CONTACTS = "e27e357d196a639aeffba55afbaa813e63779fdd467b7b6b1bd35e230184a14a"
SPEC = Path("docs/discordant-assignment.md")
CATEGORIES = ("rejected", "count", "incidence", "limited", "panel", "edge", "tied")


def diagnose(row, arm, text, ref):
    if row["stage"] != arm["stage"]:
        raise ValueError("Inconsistent stage")
    d = arm["structure"]
    if not d["valid"]:
        return "rejected", None
    shape = structure(json.loads(text))
    if levels(shape, structure(json.loads(ref["geometry_text"]))) != d:
        raise ValueError("Changed topology")
    if not d["both"]:
        return "count", None
    if not d["incidence"]:
        return "incidence", None
    pred = parse_output(text, row["drawing"])[0]
    proof = inspect(pred, reference(ref)[0])
    return classify({**arm["scores"]["raw"], **d}, proof), proof


def tables(items):
    out = []
    for k in ("geometry", "program"):
        for select in ("other_complete", "other_wins"):
            for name in CATEGORIES:
                rows = [
                    r
                    for r in items
                    if r["drawing"] == k and r[select] and r["reason"] == name
                ]
                out.append(
                    {
                        "drawing": k,
                        "subset": select,
                        "reason": name,
                        "n": len(rows),
                        "oriented": sum(r["oriented"] for r in rows),
                        "exact": sum(r["exact"] for r in rows),
                        "within_two": sum(
                            name in ("panel", "edge", "tied")
                            and max(r["proof"]["panel_gap"], r["proof"]["edge_gap"])
                            <= 2 + EPS
                            for r in rows
                        ),
                    }
                )
    return {"discordant_assignment.csv": out}


def run(root, continuation, paired, refs, validation, published):
    private(root)
    source = root / "discordant_contacts"
    out = root / "discordant_assignment"
    out.mkdir(exist_ok=True)
    m = locked(source / "all/done.json", CONTACTS)
    meta, idx = fidelity.join(continuation)
    if (
        digest(source / "protocol.json") != m["source"]
        or digest(continuation / "all.json") != fidelity.SEALS[2]
        or digest(validation / "graded.json") != fidelity.SEALS[0]
        or meta["base"] != digest(validation / "grade/protocol.json")
        or read(validation / "grade/protocol.json")["reference"] != digest(refs)
    ):
        raise ValueError("Wrong parent")
    cases, texts, seal = answers(paired, validation, False)
    targets = cohort(paired, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": CONTACTS,
        "validation": seal,
        "reference": digest(refs),
        "helpers": signature(
            (
                "edge_assignment_gap",
                "match_witness",
                "audit_edge_assignment",
                "audit_sewn_order",
                "stitch_topology",
                "project_stitch_addresses",
                "score_stitch_program",
            )
        ),
        "metrics": digest(Path("sewable/eval/metrics.py")),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    selected = []
    for i in range(1, 501):
        r = checked(source, m["files"], i)
        for row in r["errors"]:
            if row["other_complete"]:
                selected.append((i, row))
    if len(selected) != 41 or sum(r["other_wins"] for _, r in selected) != 17:
        raise ValueError("Unexpected subset")
    for part, n in (("first", 8), ("all", 41)):
        if published:
            src.src.base.check(out, part)
        if part == "all":
            src.src.base.check(out, "first")
        files = {}
        rows = []
        for j, (i, row) in enumerate(selected[:n]):
            f = out / f"case_{i:03d}.json"
            arm = row["drawing"]
            ref = targets[i - 1]
            c = read(continuation / f.name)
            if (
                digest(continuation / f.name) != idx[f.name]
                or c["rank"] != i
                or any(
                    cases[i - 1][k] != ref[k]
                    for k in ("images", "design_id", "garment_id")
                )
            ):
                raise ValueError("Wrong input")
            a = c["arms"][arm]
            reason, proof = diagnose(row, a, texts[arm][i - 1], ref)
            obj = json.loads(
                compact(
                    {
                        **row,
                        "rank": i,
                        "source": digest(out / "protocol.json"),
                        "input": m["files"][f.name],
                        "reason": reason,
                        "proof": proof,
                        "oriented": a["structure"]["oriented"],
                        "exact": a["structure"]["exact"],
                    }
                )
            )
            if not published and (part == "first" or j >= 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Changed witness")
            rows.append(obj)
            files[f.name] = digest(f)
        reports = tables(rows) if part == "all" else {}
        if not published:
            finish(out, part, files, reports)
        src.src.base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale table")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "continuation", "paired", "refs", "validation"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
