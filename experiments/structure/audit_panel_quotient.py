"""Compare connected construction cuts with the retained-subassembly limit."""

import argparse
import json
from collections import Counter
from pathlib import Path

from paired8_transfer import load_sources
from predict_stitch_program import digest, read
from seam_fragments import signature
from select_by_draft import draft
from stitch_topology import structure

from experiments.structure import audit_panel_embedding as prior
from experiments.structure import panel_quotient as solver

SPEC = Path("docs/panel-quotient.md")
STUDY = "panel_quotient"
HISTORY = "d99906ed246086961574adaa165fb75ee7918aabc9e6f64542fc577ca198c27f"
old = prior.old
store = prior.store
check = prior.check
REASONS = ("components", "loops", "seams", "search", "yes", "unresolved")


def evaluate(layout, target, prev):
    state = prev["state"]
    q = {"state": state}
    if layout is None:
        check(state == "reject")
        return q
    delta = len(layout[0]) - len(target[0])
    if delta == 0:
        check(state == "equal")
        return q
    check(abs(delta) == prev["gap"] and state == ("under" if delta < 0 else "over"))
    a, b = (layout, target) if delta < 0 else (target, layout)
    status, witness, count = solver.search(solver.graph(a), solver.graph(b))
    check(prev["signed"] in (0, 1))
    return {
        **q,
        "status": status,
        "groups": witness,
        "visits": count,
        "attach": prev["signed"],
    }


def tables(rows):
    result = {}
    for g, n in old.GROUPS.items():
        seq = [r for r in rows if g == "all" or r[g]]
        check(len(seq) == n)
        for k in old.ARMS:
            data = [r["scores"][k] for r in seq]
            for split in ("all", "under", "over"):
                use = [
                    v
                    for v in data
                    if v["state"] in ("under", "over")
                    and (split == "all" or v["state"] == split)
                ]
                counts = Counter(v["status"] for v in use)
                check(set(counts) <= set(REASONS))
                attach = sum(v["attach"] for v in use)
                common = sum(v["attach"] for v in use if v["status"] == "yes")
                low = attach + counts["yes"] - common
                high = low + sum(
                    v["status"] == "unresolved" and not v["attach"] for v in use
                )
                result[g, k, split] = {
                    "group": g,
                    "arm": k,
                    "range": split,
                    "n": n,
                    "eligible": len(use),
                    **{m: counts[m] for m in REASONS},
                    "attach": attach,
                    "overlap": common,
                    "union": low,
                    "upper": high,
                    "max_states": max((v["visits"] for v in use), default=0),
                }
    gate = []
    for k in ("geometry", "program"):
        gate.append(
            {
                "arm": k,
                **{
                    m: int(
                        all(
                            result[g, k, "all"][m] * d
                            >= result[g, k, "all"]["eligible"]
                            for g, d in (("novel", 2), ("all", 4))
                        )
                    )
                    for m in ("union", "upper")
                },
            }
        )
    return {
        "panel_quotient.csv": list(result.values()),
        "panel_quotient_gate.csv": gate,
    }


def run(root, val, adr, refs, full, published):
    store.old.private(root)
    cfg = read(root / prior.STUDY / "protocol.json")
    hashes, get, _, cases, texts, ref = load_sources(val, adr, refs)
    check(
        cfg["drawings"] == hashes
        and cfg["refs"] == digest(refs)
        and cfg["code"] == digest(Path(prior.__file__))
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": {prior.STUDY: HISTORY, **cfg["archives"]},
        "modules": [
            digest(Path(x.__file__)) for x in (old, old.level, solver, prior, store)
        ],
        "helpers": signature(
            (
                "paired8_transfer",
                "select_by_draft",
                "score_stitch_program",
                "paired_endpoint",
                "stitch_topology",
                "audit_realized_graphs",
                "score_anonymous_beam",
            )
        ),
        "refs": cfg["refs"],
        "drawings": hashes,
    }

    def calculate(i, items, sig):
        prev, occ, base = items
        _, _, q = get(i)
        j = i - 1
        check(
            q == occ["source8"]
            and all(prev["input"][k] == sig[k] for k in cfg["archives"])
            and all(
                cases[j][k] == ref[j][k] for k in ("design_id", "garment_id", "images")
            )
        )
        target = structure(json.loads(ref[j]["geometry_text"]))
        out = {}
        for k in old.ARMS:
            layout = (
                old.level.named(base["plans"]["joint"])
                if k == "joint"
                else draft(texts[k][j], k)
            )
            out[k] = evaluate(layout, target, prev["results"][k])
        return {**{k: prev[k] for k in old.GROUPS if k != "all"}, "scores": out}

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, calculate, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
