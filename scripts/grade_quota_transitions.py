"""Grade the sealed plan alternatives and audit local training coverage."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from decode_quota_transitions import STAGES
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_parallel_quotas import MODES, evaluate
from partition_planned_support import GROUPS
from predict_stitch_program import digest, record_json
from quota_transitions import Inventory, steps, train_plans
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from train_panel_counts import extract
from train_planned_stitches import ARMS


def support(p, inv, plans):
    full = tuple(map(tuple, p))
    return {
        "in_train": int(full in plans),
        "local_ok": int(bool(p) and all(q in inv.triples for q in full)),
        "interface_ok": int(bool(p) and all(t in inv.observed for t in steps(p))),
    }


def tables(rows):
    scores = []
    for tag in ("all", "unseen", *GROUPS):
        g = [r for r in rows if tag in r["tags"]]
        if not g:
            continue
        for stage in STAGES:
            for a in ARMS:
                for m in MODES:

                    def count(k, s=stage, a=a, m=m, g=g):
                        return [r["results"][s][a][m][k] for r in g]

                    v = {k: sum(count(k)) for k in g[0]["results"][stage][a][m]}
                    for k in ("both", "degrees", "incidence", "exact"):
                        for ref in STAGES[:2]:
                            diff = [
                                x - y
                                for x, y in zip(count(k), count(k, ref), strict=True)
                            ]
                            v[f"{k}_{ref}_gain"] = diff.count(1)
                            v[f"{k}_{ref}_loss"] = diff.count(-1)
                    for s in ("target", stage):
                        for k in ("in_train", "local_ok", "interface_ok"):
                            v[("target_" if s == "target" else "") + k] = sum(
                                r["support"][s][k] for r in g
                            )
                    scores.append(
                        dict(support=tag, stage=stage, arm=a, method=m, n=len(g), **v)
                    )
    return {"scores.csv": scores}


def run(data, paired, refs, decoded, prior, reveal, baseline, out, first):
    part = "first" if first else "all"
    dm, df = inputs(decoded, part, "decode_quota_transitions")
    pm, pf = inputs(prior, "all", "reassign_planned_edges")
    _, rf = inputs(reveal, "all", "reveal_panel_budgets")
    bm, bf = inputs(baseline, "all", "grade_parallel_quotas")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and pm["refs"] == bm["refs"] == digest(refs)
        and pm["reveal"] == digest(reveal / "all/done.json")
        and dm["paired"] == digest(paired / "paired.json")
        and dm["training"] == digest(data / "protocol.json")
        and bm["prior"] == digest(prior / "all/done.json")
    ):
        raise ValueError("Split drift")
    plans = train_plans(data, dm["paired"])
    inv = Inventory(plans)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "quota_transitions",
                    "decode_quota_transitions",
                    "grade_parallel_quotas",
                    "balance_panel_quotas",
                    "score_prefix_beam",
                    "score_anonymous_beam",
                    "beam_contour_capacity",
                    "draw_port_stream",
                    "stitch_topology",
                    "train_panel_counts",
                    "score_coupled_images",
                    "partition_planned_support",
                )
            ),
            "refs": digest(refs),
            "decoded": digest(decoded / "protocol.json"),
            "sources": [digest(q / "all/done.json") for q in (prior, reveal, baseline)],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_quota_transitions")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        d = checked(decoded, df, i)
        p = checked(prior, pf, i)
        q = checked(reveal, rf, i)
        base = checked(baseline, bf, i)
        if not (
            d["input"] == base["input"]
            and p["tags"] == q["tags"] == base["tags"]
            and set(d["plans"]) == set(STAGES)
            and extract(q["actions"]["geometry"]["quota"])
            == list(map(tuple, q["quota"]))
        ):
            raise ValueError("Unpaired plans")
        result = evaluate(structure(json.loads(ref["geometry_text"])), d, p)
        audit = {"target": support(q["quota"], inv, plans)}
        for k in STAGES:
            audit[k] = support(d["plans"][k]["plan"], inv, plans)
            if k in STAGES[:2] and result[k] != base["results"][k]:
                raise ValueError("Changed baseline")
            if k in STAGES[2:] and d["plans"][k]["plan"] and not audit[k][k + "_ok"]:
                raise ValueError("Unsupported proposal")
        r = {
            "rank": i,
            "source": stamp,
            "input": df[name],
            "tags": p["tags"],
            "support": audit,
            "results": result,
        }
        if pilot and i <= 120 and checked(out, pilot, i) != r:
            raise ValueError("Changed pilot")
        record_json(out / name, r)
        files[name] = digest(out / name)
        rows.append(r)
    if len(rows) != (8 if first else 388):
        raise ValueError("Missing cases")
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "data",
        "paired",
        "refs",
        "decoded",
        "prior",
        "reveal",
        "baseline",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
