"""Contrast free-edge subdivisions with sewn-only matching on raw 8B drawings."""

import argparse
import json
from pathlib import Path

import paired_fidelity as fidelity
import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_endpoint import locked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from experiments.structure import evaluate_walk as base
from experiments.structure import sewn_mapping as engine
from sewable.gen.stitch_program import compact

CONTACTS = "e27e357d196a639aeffba55afbaa813e63779fdd467b7b6b1bd35e230184a14a"
SPEC = Path("docs/free-competition.md")
STUDY = "free_competition"
ARMS = ("geometry", "program")
REASONS = ("rejected", "order", "panel", "positive", "tied", "signed")
SUBSETS = ("all", "unseen", "one_sided", "lost", "lost_order", "miss_order")


def analyze(text, k, arm, ref, row):
    old = arm["scores"]["raw"]
    if old["generation_rejected"]:
        data = {
            "reason": "rejected",
            "oriented": 0,
            "gap": None,
            "results": {
                v: dict.fromkeys(("matched", "complete", "signed", "changed"), 0)
                for v in engine.VARIANTS
            },
        }
    else:
        data = engine.compare(parse_output(text, k)[0], ref)
    z = data["results"]["original"]
    if (
        z["matched"] != old["matched"]
        or z["complete"] != old["complete"]
        or data["oriented"] != arm["structure"]["oriented"]
        or z["complete"] != int(row is None)
    ):
        raise ValueError(
            f"Different raw result for {k} {z} {old['matched']} {old['complete']} {data['oriented']} {arm['structure']['oriented']}"
        )
    one = int(row is not None and row["other_complete"])
    lost = int(row is not None and row["other_wins"])
    data.update(
        one_sided=one,
        lost=lost,
        lost_order=lost * data["oriented"],
        miss_order=(1 - z["complete"]) * data["oriented"],
    )
    return data


def tables(rows):
    changes = []
    obstacles = []
    for k in ARMS:
        for sub in SUBSETS:
            data = [
                r[k]
                for r in rows
                if sub == "all" or (r["unseen"] if sub == "unseen" else r[k][sub])
            ]
            common = {"drawing": k, "subset": sub, "n": len(data)}
            obstacles.append(
                {
                    **common,
                    **{t: sum(v["reason"] == t for v in data) for t in REASONS},
                    "gap_above_two": sum((v["gap"] or 0) > 2 + 1e-8 for v in data),
                }
            )
            for name in engine.VARIANTS:
                pairs = [(r["results"][name], r["results"]["original"]) for r in data]
                stats = {
                    t: sum(a[t] for a, b in pairs)
                    for t in ("matched", "complete", "signed", "changed")
                }
                stats["count_change"] = sum(
                    a["matched"] != b["matched"] for a, b in pairs
                )
                for t in ("complete", "signed"):
                    stats[t + "_gain"] = sum(a[t] > b[t] for a, b in pairs)
                    stats[t + "_loss"] = sum(a[t] < b[t] for a, b in pairs)
                changes.append({**common, "variant": name, **stats})
    return {"free_competition.csv": changes, "free_obstacles.csv": obstacles}


def validate(reports):
    data = reports["free_competition.csv"]
    for k, n, one, lost in (("geometry", 141, 13, 7), ("program", 126, 28, 10)):
        seq = {
            r["subset"]: r
            for r in data
            if r["drawing"] == k and r["variant"] == "original"
        }
        if (
            seq["all"]["complete"],
            seq["one_sided"]["n"],
            seq["lost"]["n"],
            seq["lost_order"]["n"],
            seq["unseen"]["n"],
        ) != (n, one, lost, 6, 111):
            raise ValueError("Cohort mismatch")


def run(root, continuation, paired, refs, validation, published):
    torch.set_num_threads(1)
    private(root)
    source = root / "discordant_contacts"
    out = root / STUDY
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
                "match_witness",
                "stitch_topology",
                "project_stitch_addresses",
                "score_stitch_program",
            )
        ),
        "engine": digest(Path(engine.__file__)),
        "metrics": digest(Path("sewable/eval/metrics.py")),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")

    for part, n in (("first", 8), ("all", 500)):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        rows = []
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            labels = checked(source, m["files"], i)
            errors = {r["drawing"]: r for r in labels["errors"]}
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
            gt = reference(ref)[0]
            data = {
                k: analyze(texts[k][i - 1], k, c["arms"][k], gt, errors.get(k))
                for k in ARMS
            }
            obj = json.loads(
                compact(
                    {
                        **data,
                        "rank": i,
                        "unseen": c["unseen"],
                        "source": digest(out / "protocol.json"),
                        "input": m["files"][f.name],
                    }
                )
            )
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different correspondence")
            rows.append(obj)
            files[f.name] = digest(f)
            if i % 50 == 0:
                print(i, flush=True)
        reports = tables(rows) if part == "all" else {}
        if reports:
            validate(reports)
        if not published:
            finish(out, part, files, reports)
        base.check(out, part)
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
