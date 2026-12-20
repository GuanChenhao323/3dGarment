"""Evaluate the frozen sewn-slot readers on the original Joint development lists."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated
from audit_seam_menus import SEALED
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from fit_edge_budgets import hidden
from fit_stitch_address_table import config
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from rank_seam_probability import PLANS
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import evaluate_walk as base
from experiments.structure import paired_walk
from experiments.structure import sewn_addresses as core
from experiments.structure.study_sewn_addresses import METRICS

SPEC = Path("docs/sewn-address-development.md")
PICKS = ("first", "procedure", "any")


def choices(scores, index):
    if (
        len(scores) != 4
        or index not in range(4)
        or any(
            v["named"] and not v["ordinal"] or v["ordinal"] and not v["named"]
            for v in scores
        )
    ):
        raise ValueError("Candidate or order mismatch")
    return {
        "first": scores[0],
        "procedure": scores[index],
        "any": {m: max(s[m] for s in scores) for m in core.READERS},
    }


def passes(counts):
    x = {(r["support"], r["method"]): r for r in counts if r["pick"] == "first"}

    def change(tag, k):
        return x[tag, "ordinal"][k] - x[tag, "named"][k]

    return (
        change("all", "role") >= 0
        and change("all", "full") >= 3
        and min(change(tag, "full") for tag in ("unseen", "novel")) >= 0
    )


def tables(rows):
    counts = []
    effects = []
    for tag, n in SUPPORT.items():
        sub = [r for r in rows if tag == "all" or r[tag]]
        if len(sub) != n:
            raise ValueError("Cohort drift")
        for pick in PICKS:
            data = {}
            for m in core.READERS:
                a = np.array([r["scores"][pick][m] for r in sub])
                data[m] = (a[:, None] > np.arange(4)).astype(int)
                counts.append(
                    {
                        "support": tag,
                        "pick": pick,
                        "method": m,
                        "n": n,
                        **{
                            k: int(v)
                            for k, v in zip(METRICS, data[m].sum(0), strict=True)
                        },
                    }
                )
            delta = data["ordinal"] - data["named"]
            for k, col, b in zip(
                METRICS, delta.T, cluster([r["group"] for r in sub], delta), strict=True
            ):
                effects.append(
                    {
                        "support": tag,
                        "pick": pick,
                        "metric": k,
                        "gain": int((col > 0).sum()),
                        "loss": int((col < 0).sum()),
                        **{
                            t: b[t] for t in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    return {
        "slotdev_counts.csv": counts,
        "slotdev_pairs.csv": effects,
        "slotdev_gate.csv": [{"draw_joint": int(passes(counts))}],
    }


def predict(features, data, serial, plain, root, paired, ids):
    p = root / "edge_budget_plans"
    archive, idx = inputs(p, "all", "rank_edge_budgets")
    _, keys, vocab, _, cfg, _ = hidden(features, data, serial, plain, root, "val")
    if (
        not archive["paired"] == cfg["paired"] == digest(paired / "paired.json")
        or digest(p / "all/done.json") != PLANS
    ):
        raise ValueError("Wrong plans")
    banks, n = core.fit(g for _, _, g in base.rows(paired, "program", 0, 10000))
    print("training", n, flush=True)
    for i in ids:
        cs = checked(p, idx, i)["candidates"]
        if len(cs) != 4:
            raise ValueError("Wrong width")
        rec = []
        for v in cs:
            g = core.restore(keys, vocab, v)
            q = core.decisions(g, banks)
            if (
                g["stitches"] != v["links"]
                or q["votes"]["named"]["ops"] != v["codes"]["procedure"]
            ):
                raise ValueError("Named command drift")
            rec.append(q)
        yield {"rank": i, "plan": idx[f"case_{i:03d}.json"], "proposals": rec}


def grade(paired, root, refs, pred, ids):
    src = root / "seam_mass_grade"
    meta, idx = inputs(src, "all", "grade_seam_probability")
    if (
        digest(src / "all/done.json") != SEALED
        or meta["paired"] != digest(paired / "paired.json")
        or meta["refs"] != digest(refs)
        or meta["inputs"][0] != PLANS
    ):
        raise ValueError("Wrong baseline")
    files = read(pred / "all/done.json")["files"]
    truth = cohort(paired, refs)
    for i in ids:
        ref = truth[i - 1]
        old = checked(src, idx, i)
        row = checked(pred, files, i)
        if row["plan"] != old["input"][0] or old["pick"]["joint"] != 0:
            raise ValueError("Unpaired plans")
        target = annotated(
            structure(json.loads(ref["geometry_text"])), truth=expected(*reference(ref))
        )
        values = [core.scores(v, target) for v in row["proposals"]]
        for s, b in zip(values, old["options"], strict=True):
            if any(
                int(s["named"] >= j) != b[k]
                for j, k in enumerate(("oriented", "kind", "donor", "full"), 1)
            ):
                raise ValueError("Named baseline mismatch")
        pos = old["pick"]["procedure"]
        yield {
            "rank": i,
            "procedure": pos,
            "levels": values,
            "scores": choices(values, pos),
            **{k: old[k] for k in ("group", "novel", "unseen")},
        }


def run(features, data, serial, plain, root, paired, stage, refs, first, published):
    private(root)
    if (first and published) or (stage == "grade") != (refs is not None):
        raise ValueError("Invalid stage or reference access")
    study = root / "slot_development"
    out = study / stage
    out.mkdir(parents=True, exist_ok=True)
    ids = PILOT if first else range(1, 501)
    part = "first" if first else "all"
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "plans": PLANS,
        "fit": config(paired),
        "implementation": [digest(Path(m.__file__)) for m in (base, core, paired_walk)],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "fit_stitch_address_table",
                "cluster_plan_rules",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "fit_edge_budgets",
                "boundary_bundles",
                "stitch_topology",
            )
        ),
        "source": digest(root / "sewn_slots/predict/all/done.json"),
    }
    if stage == "predict":
        stream = predict(features, data, serial, plain, root, paired, ids)
    else:
        pred = study / "predict"
        base.check(pred, "all")
        if (
            read(pred / "protocol.json") != stamp
            or len(read(pred / "all/done.json")["files"]) != 500
        ):
            raise ValueError("Prediction seal")
        stamp.update(
            pred=digest(pred / "all/done.json"), refs=digest(refs), baseline=SEALED
        )
        stream = grade(paired, root, refs, pred, ids)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    source = digest(out / "protocol.json")
    rows = []
    saved = {}
    for j, r in zip(ids, stream, strict=True):
        if j != r["rank"]:
            raise ValueError("Rank mismatch")
        path = out / f"case_{j:03d}.json"
        obj = {**r, "source": source}
        if published or not first and j in PILOT:
            if read(path) != obj:
                raise ValueError("Case drift")
        else:
            record_json(path, obj)
        saved[path.name] = digest(path)
        if stage == "grade":
            rows.append(r)
    extra = tables(rows) if rows and not first else {}
    if not published:
        finish(out, part, saved, extra)
    for k, v in extra.items():
        f = out / part / k
        if (
            render(v) != f.read_bytes()
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Summary drift")
        print(k, digest(f))
    print(stage, part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(key, type=Path)
    p.add_argument("stage", choices=("predict", "grade"))
    p.add_argument("--refs", type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
