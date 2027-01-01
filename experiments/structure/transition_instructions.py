"""Test signed program availability in the S455 Whole list under common mappings."""

import argparse
import json
from pathlib import Path

import audit_ordered_instructions as ordered
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_count_transitions as prior
from experiments.structure.grade_transition_votes import GRADE
from experiments.structure.transition_votes import DRAW

STUDY = "transition_instructions"
SPEC = Path("docs/transition-instructions.md")
READERS = ("equal", "mode", "operations")
MODES = ("sewn", "exact")
pred = prior.pred


def measure(v, r, targets):
    if r.get("failure") or not r["incidence"]:
        if r.get("oriented") or r.get("exact"):
            raise ValueError("Invalid nesting")
        return {m: {k: 0 for k in READERS} for m in MODES}
    data = ordered.named(v)
    result = {m: {} for m in MODES}
    for k in READERS:
        ops = [0] * len(data[1]) if k == "equal" else v[k]
        annot = ordered.annotated(data, ops=ops)
        for m in MODES:
            level = int(ordered.match(ordered.rings(annot, m == "sewn"), targets[m]))
            if bool(level) != bool(r["oriented" if m == "sewn" else "exact"]):
                raise ValueError("Wrong structural match")
            result[m][k] = level
        if result["exact"][k] > result["sewn"][k]:
            raise ValueError("Structure relaxation failed")
    return result


def assess(items, sig, ref):
    d, h, g = items
    raw = pred.pred.base.STUDY
    if (
        d["input"][raw] != sig[raw]
        or g["input"][raw] != sig[raw]
        or g["input"][pred.STUDY] != sig[pred.STUDY]
    ):
        raise ValueError("Wrong images")
    target = ordered.annotated(
        ordered.structure(json.loads(ref["geometry_text"])),
        truth=ordered.expected(*ordered.reference(ref)),
    )
    targets = {m: ordered.rings(target, m == "sewn") for m in MODES}
    ids = [d["choices"].index(a) for a in d["order"]["whole"][:3]]
    first = measure(h["plans"]["height"], g["height"], targets)
    all_plans = [first] + [measure(d["plans"][i], g["events"][i], targets) for i in ids]
    whole = {m: {k: max(a[m][k] for a in all_plans) for k in READERS} for m in MODES}
    result = g["results"]["whole"]
    if any(
        int(whole[m]["equal"] > 0) != result["oriented" if m == "sewn" else "exact"]
        for m in MODES
    ):
        raise ValueError("Lost structural coverage")
    return {
        **{k: g[k] for k in ("unseen", "novel", "missing")},
        "height": first,
        "whole": whole,
        "gains": result["added"],
        "graphs": {"height": g["height"]["incidence"], "whole": result["incidence"]},
    }


def tables(rows):
    counts = []
    pairs = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42), ("missing", 26)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Wrong cohort")
        for arm in ("height", "whole", "gains"):
            v = [r for r in sub if r["gains"]] if arm == "gains" else sub
            policy = "whole" if arm == "gains" else arm
            for m in MODES:
                key = {"group": g, "pool": arm, "resolution": m, "n": len(v)}
                for k in READERS:
                    levels = [r[policy][m][k] for r in v]
                    counts.append(
                        {
                            **key,
                            "reader": k,
                            "graph": sum(r["graphs"][policy] for r in v),
                            **{
                                label: sum(x >= j for x in levels)
                                for j, label in enumerate(ordered.STAGES, 1)
                            },
                        }
                    )
                cells = [
                    (r[policy][m]["operations"] == 4, r[policy][m]["mode"] == 4)
                    for r in v
                ]
                pairs.append(
                    {
                        **key,
                        "both": cells.count((True, True)),
                        "predicted": cells.count((True, False)),
                        "mode": cells.count((False, True)),
                        "neither": cells.count((False, False)),
                    }
                )
    return {
        "transition_instruction_counts.csv": counts,
        "transition_instruction_pairs.csv": pairs,
    }


def run(root, paired, refs, full, published):
    cfg = read(root / prior.STUDY / "protocol.json")
    if not (
        cfg["paired"] == digest(paired / "paired.json")
        and cfg["refs"] == digest(refs)
        and cfg["code"] == digest(Path(prior.__file__))
        and cfg["archives"][pred.STUDY] == DRAW
    ):
        raise ValueError("Input drift")
    cohort = ordered.cohort(paired, refs)
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "archives": {
            pred.STUDY: DRAW,
            pred.pred.base.STUDY: pred.pred.CONTROL,
            prior.STUDY: GRADE,
        },
        "modules": [digest(Path(v.__file__)) for v in (prior, pred, pred.store)],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
                "stitch_topology",
            )
        ),
    }
    if full:
        pred.store.old.base.check(root / STUDY, "first")
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: assess(items, sig, cohort[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
